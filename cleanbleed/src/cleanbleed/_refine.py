"""Experimental target-specific cross-fitted cancellation."""
import numpy as np
from scipy.signal import stft,istft
from scipy.ndimage import uniform_filter
def sm(z):
 return uniform_filter(z,(3,7),mode='nearest')
def powr(z):return sm(abs(z)**2)+1e-14
def coh(z,b):
 p=powr(z);q=powr(b)
 c=sm((z*b.conj()).real)+1j*sm((z*b.conj()).imag)
 return np.clip(abs(c)**2/(p*q),0,1)
def refine(v,refs,n=4096,fs=44100):
 # References are refined estimates, not raw microphones.
 T=stft(v,fs=fs,nperseg=n,noverlap=3*n//4)[2]
 R=stft(refs,fs=fs,nperseg=n,noverlap=3*n//4,axis=-1)[2]
 F,L=T.shape
 Z=np.concatenate([np.roll(R,k,axis=-1) for k in [-1,0,1]],axis=0).transpose(1,2,0)
 Z[:,0]=0; Z[:,-1]=0
 P=powr(T)
 # Downweight vocal-dominant bins, avoid tiny-power weights.
 w=1/(P+.03*np.mean(P,axis=1,keepdims=True)+1e-12)
 block=np.arange(L)//max(4,round(.35*fs/(n//4)))
 # Fit each fold on alternate temporal blocks; predict the held-out blocks.
 B=np.zeros_like(T)
 for fold in range(2):
  test=(block%2==fold)
  wfit=w*(~test)[None,:]
  A=np.einsum('ftj,ft,ftk->fjk',Z.conj(),wfit,Z,optimize=True)
  b=np.einsum('ftj,ft,ft->fj',Z.conj(),wfit,T,optimize=True)
  d=np.maximum(A.diagonal(axis1=-2,axis2=-1).real,1e-12)
  A+=.15*d[:,:,None]*np.eye(Z.shape[-1])
  h=np.linalg.solve(A,b[...,None])[...,0]
  B[:,test]=np.einsum('ftj,fj->ft',Z[:,test],h)
 C=coh(T,B)
 # Reliability: positive local phase consistency. Prediction can be wrong if
 # violin and vocal perform the same melody; never treat this as a clean oracle.
 cr=sm((T*B.conj()).real)
 q=powr(B)
 align=np.clip(cr/(np.sqrt(P*q)),0,1)
 # Cap predicted interfering component before any subtraction.
 cap=np.minimum(1,.80*abs(T)/(abs(B)+1e-12))
 Bcap=B*cap
 # Use smoothed power and evidence from cross-fitted predictor.
 ratio=C*q/(P+1e-14)
 # Phase-coherent fractional cancellation, and an alternative mask-only version.
 A=T-.65*align*Bcap
 Mask=np.maximum(.15,1/np.sqrt(1+4*ratio))
 Hybrid=np.maximum(.12,1/np.sqrt(1+6*ratio))
 result={'mask':T*Mask,'cancel':A,'hybrid':(T-.8*align*Bcap)*Hybrid,
          'aggressive':(T-.95*align*Bcap)*np.maximum(.08,1/np.sqrt(1+15*ratio)),
          'estimated_interference':B}
 def inv(s):return istft(s,fs=fs,nperseg=n,noverlap=3*n//4)[1][:len(v)]
 return {k:inv(z) for k,z in result.items()},float(np.sum(P*C)/np.sum(P)),float(10*np.log10(np.sum(q)/np.sum(P)))