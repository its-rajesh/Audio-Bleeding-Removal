"""CleanBleed post-filter: model-guided multichannel Wiener reconstruction + spatial mask.

Vendored from the CleanBleed post-processing package (its-rajesh/Audio-Bleeding-Removal
PR #2, branch cleanbleed-package, v0.1.0), estimates mode. Training-free: given K
synchronized close-mic tracks and K initial estimates from any separator, it fits
X = H Y + E per frequency, reconstructs with a multichannel Wiener filter, and applies
a source-aware residual mask (alpha) and spatial interference mask (beta).
Requires at least two tracks.
"""
import numpy as np
from scipy.signal import stft, istft
from scipy.ndimage import uniform_filter

def smooth(p, size):
    return uniform_filter(p, size=size, mode='nearest')

def power(z):
    return smooth(abs(z)**2, (1,3,7)) + 1e-14

def fit(z,t,w,ridge=.05):
    """Frequency-wise weighted complex ridge regression."""
    result=np.empty_like(t)
    for i in range(0,len(t),128):
        zz=z[i:i+128]; ww=w[i:i+128]; tt=t[i:i+128]
        A=np.einsum('ftj,ft,ftk->fjk',zz.conj(),ww,zz,optimize=True)
        b=np.einsum('ftj,ft,ft->fj',zz.conj(),ww,tt,optimize=True)
        d=np.maximum(A.diagonal(axis1=-2,axis2=-1).real,1e-12)
        A+=ridge*d[:,:,None]*np.eye(zz.shape[-1])
        h=np.linalg.solve(A,b[...,None])[...,0]
        result[i:i+128]=np.einsum('ftj,fj->ft',zz,h)
    return result

def _enhance_block(x, y, fs, n_fft, alpha, beta, min_gain):
    """Return enhancement profiles, preserving native waveform gain.
    x,y: (channels,samples), same order, time aligned.
    """
    if x.shape!=y.shape or x.ndim!=2 or len(x)<2 or x.shape[-1]<n_fft:
        raise ValueError("Expected >=2 aligned input/output channels, at least one FFT long")
    noverlap=3*n_fft//4
    def tf(s):
        return stft(s,fs=fs,nperseg=n_fft,noverlap=noverlap,axis=-1)[2]
    X,Y=tf(x),tf(y);K,F,T=X.shape
    P=power(Y)
    xx=X.transpose(1,2,0);yy=Y.transpose(1,2,0)
    # Fit X = H Y + E; ridge scaled by each input's power.
    A=np.einsum('ftj,ftk->fjk',yy.conj(),yy)
    B=np.einsum('ftj,ftk->fjk',yy.conj(),xx)
    d=np.maximum(A.diagonal(axis1=-2,axis2=-1).real,1e-12)
    A+=.01*d[:,:,None]*np.eye(K)
    H=np.linalg.solve(A,B).transpose(0,2,1)
    E=xx-np.einsum('fij,ftj->fti',H,yy)
    Rn=np.einsum('fti,ftj->fij',E,E.conj())/T
    # Prior variances derived from GIRNet, with a weak frequency-dependent floor.
    V=P.transpose(1,2,0)+np.mean(P,axis=-1).T[:,None,:]*.0033
    # Frequency batches avoid allocating the full F x T x K x K covariance.
    Z=np.empty_like(Y)
    for a in range(0,F,128):
        b=min(a+128,F); h=H[a:b]; v=V[a:b]; hv=h[:,None,:,:]*v[:,:,None,:]
        R=hv@h[:,None,:,:].conj().swapaxes(-1,-2)+Rn[a:b,None,:,:]+1e-10*np.eye(K)[None,None]
        dx=np.linalg.solve(R,xx[a:b,...,None])[...,0]
        Z[:,a:b]=np.einsum('fij,fti,ftj->ftj',h.conj(),dx,v).transpose(2,0,1)
    # Analyze the residual of original GIRNet output for cross-source evidence.
    w=(P/(P.sum(axis=0,keepdims=True)+1e-12))**2
    g=np.clip(np.sum(w*(Y.conj()*X).real,axis=(1,2))/np.maximum(np.sum(w*abs(Y)**2,axis=(1,2)),1e-12),.2,5)
    D=X/g[:,None,None]-Y
    N=power(D)
    C=[]
    for i in range(K):
        others=np.delete(Y,i,axis=0)
        z=np.concatenate([np.roll(others,k,axis=-1) for k in [-1,0,1]],axis=0).transpose(1,2,0)
        z[:,:1]=0;z[:,-1:]=0
        w=1/(P[i]+.02*np.mean(P[i],axis=1,keepdims=True)+1e-12)
        rhat=fit(z,D[i],w,.05)
        cross=smooth((D[i]*rhat.conj()).real,(3,7))+1j*smooth((D[i]*rhat.conj()).imag,(3,7))
        C.append(np.clip(abs(cross)**2/(N[i]*(smooth(abs(rhat)**2,(3,7))+1e-14)),0,1))
    C=np.array(C)
    # Estimate interfering source image power at each target microphone.
    # Sum powers rather than complex amplitudes (uncorrelated-source approximation).
    H2=abs(H)**2
    Pz=power(Z)
    diag=H2.diagonal(axis1=-2,axis2=-1).T[:,:,None]
    B=np.maximum(np.einsum('fij,jft->ift',H2,Pz)-diag*Pz,0)
    spatial=B/(diag*Pz+1e-14)
    Q=N*(.15+.85*C)/(P+1e-14)
    M=np.maximum(min_gain,1/np.sqrt(1+alpha*Q+beta*spatial))
    return istft(Z*M,fs=fs,nperseg=n_fft,noverlap=noverlap)[1][...,:x.shape[1]]


PRESETS = {"spatial": (2., 2.), "extra": (5., 4.), "maximum": (10., 6.)}


def cleanbleed_postfilter(mixture, estimate, sample_rate, *, preset="extra", alpha=None,
                          beta=None, min_gain=.05, n_fft=8192, block_seconds=10.,
                          overlap_seconds=1.):
    """Return post-filtered (channels, samples) audio; same length, order and scale."""
    x = np.asarray(mixture, dtype=np.float64)
    y = np.asarray(estimate, dtype=np.float64)
    if x.shape != y.shape or x.ndim != 2 or len(x) < 2:
        raise ValueError("CleanBleed post-filter needs >=2 aligned tracks and matching estimates")
    if preset not in PRESETS:
        raise ValueError(f"Unknown preset {preset!r}; choose from {sorted(PRESETS)}")
    a = PRESETS[preset][0] if alpha is None else float(alpha)
    b = PRESETS[preset][1] if beta is None else float(beta)
    if not np.isfinite([a, b, min_gain]).all() or min(a, b) < 0 or not 0 < min_gain <= 1:
        raise ValueError("alpha and beta must be finite and nonnegative; min_gain in (0, 1]")
    if not isinstance(n_fft, (int, np.integer)) or n_fft < 16 or n_fft % 4:
        raise ValueError("n_fft must be an integer >= 16 divisible by four")
    block = round(block_seconds * sample_rate)
    overlap = round(overlap_seconds * sample_rate)
    if block < n_fft or not 0 <= overlap <= block // 2:
        raise ValueError("block must be >= n_fft and overlap <= half a block")

    def process(xb, yb):
        length = xb.shape[-1]
        pad = max(0, n_fft - length)
        xb = np.pad(xb, ((0, 0), (0, pad)))
        yb = np.pad(yb, ((0, 0), (0, pad)))
        return _enhance_block(xb, yb, sample_rate, n_fft, a, b, min_gain)[..., :length]

    L = x.shape[-1]
    if L <= block:
        out = process(x, y)
    else:
        out = np.zeros_like(x)
        weights = np.zeros(L)
        start = 0
        while start < L:
            end = min(start + block, L)
            z = process(x[:, start:end], y[:, start:end])
            w = np.ones(end - start)
            if start and overlap:
                w[:overlap] = np.linspace(0, 1, overlap, endpoint=False)
            if end < L and overlap:
                w[-overlap:] = np.linspace(1, 0, overlap, endpoint=False)
            out[:, start:end] += z * w
            weights[start:end] += w
            if end == L:
                break
            start = end - overlap
        out /= weights
    if not np.isfinite(out).all():
        raise RuntimeError("CleanBleed post-filter produced nonfinite audio")
    return out.astype(np.float32)
