"""WAV / NumPy mask command-line interface."""
import argparse
from pathlib import Path
import sys
import numpy as np
from scipy.io import wavfile
from .api import clean, PRESETS

def read_wav(path):
    fs, s = wavfile.read(path)
    if s.dtype.kind == "i":
        s = s.astype(np.float64) / (2 ** (8*s.dtype.itemsize-1))
    elif s.dtype == np.uint8:
        s = (s.astype(np.float64)-128)/128
    elif s.dtype.kind == "f":
        s = s.astype(np.float64)
    else:
        raise ValueError(f"unsupported WAV format: {path}")
    if s.ndim == 1:
        s = s[:,None]
    if s.ndim != 2:
        raise ValueError(f"invalid WAV dimensions: {path}")
    return fs, s.T

def _group(path, suffix):
    m={}
    for f in sorted(path.glob("*.wav")):
        if f.stem.endswith(suffix):
            name=f.stem[:-len(suffix)] if suffix else f.stem
            if not name or name in m:
                raise ValueError(f"ambiguous name: {f}")
            m[name]=f
    if not m:
        raise ValueError(f"no WAVs matching suffix {suffix!r} in {path}")
    return m

def _read_group(group, names):
    fs=None
    signals=[]
    for name in names:
        f,s=read_wav(group[name])
        if s.shape[0]!=1:
            raise ValueError(f"directory mode requires mono WAV: {group[name]}")
        if fs is not None and f!=fs:
            raise ValueError("mixed sample rates")
        fs=f;signals.append(s[0])
    if len({len(s) for s in signals})!=1:
        raise ValueError("unequal track lengths; align inputs before running")
    return fs,np.stack(signals)

def _load_masks(path):
    # Never unpickle data supplied by the user.
    m=np.load(path,allow_pickle=False)
    if isinstance(m,np.lib.npyio.NpzFile):
        with m:
            if "masks" not in m:
                raise ValueError("NPZ must have a 'masks' array")
            return m["masks"]
    return m

def _wizard():
    print("CleanBleed — offline multitrack post-filter")
    mixture=input("Mixture WAV or folder: ").strip()
    kind=input("Initial estimate type [waveforms/masks] (waveforms): ").strip().lower() or "waveforms"
    if kind not in ("waveforms","masks"):
        raise ValueError("choose waveforms or masks")
    estimates=input("Estimate WAV/folder or mask NPY/NPZ: ").strip()
    output=input("Output folder: ").strip()
    preset=input("Suppression [spatial/extra/maximum] (extra): ").strip() or "extra"
    args=["--mixture",mixture,"--output",output,"--preset",preset]
    args.extend(["--estimates" if kind=="waveforms" else "--masks",estimates])
    if kind=="masks":
        args+=["--mask-n-fft",input("Mask FFT size: ").strip(),
               "--mask-hop",input("Mask hop length: ").strip()]
    if Path(mixture).is_dir():
        args+=["--mixture-suffix",input("Mixture filename suffix (_input): ").strip() or "_input"]
        if kind=="waveforms":
            args+=["--estimate-suffix",input("Estimate filename suffix (_estimate): ").strip() or "_estimate"]
    return args

def parser():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mixture",required=True,type=Path,help="multichannel WAV or folder of mono close-mic WAVs")
    g=p.add_mutually_exclusive_group(required=True)
    g.add_argument("--estimates",type=Path,help="matching multichannel WAV or mono track folder")
    g.add_argument("--masks",type=Path,help="NPY or NPZ with masks array, K x F x T")
    p.add_argument("--output",required=True,type=Path,help="new or existing output directory; files are never overwritten")
    p.add_argument("--mixture-suffix",default="_input")
    p.add_argument("--estimate-suffix",default="_estimate")
    p.add_argument("--mask-n-fft",type=int)
    p.add_argument("--mask-hop",type=int)
    p.add_argument("--preset",choices=PRESETS,default="extra")
    p.add_argument("--alpha",type=float,help="override residual suppression strength")
    p.add_argument("--beta",type=float,help="override spatial suppression strength")
    p.add_argument("--min-gain",type=float,default=.05)
    p.add_argument("--n-fft",type=int,default=8192,help="post-filter STFT FFT length (not mask FFT)")
    p.add_argument("--block-seconds",type=float,default=10.)
    p.add_argument("--overlap-seconds",type=float,default=1.)
    p.add_argument("--refine-target",action="append",default=[],help="optional experimental refinement: track name or zero-based channel index, repeatable")
    p.add_argument("--refine-mode",choices=("mask","cancel","hybrid","aggressive"),default="hybrid")
    return p

def main(argv=None):
    p=parser()
    try:
        args=p.parse_args(_wizard() if argv is None and len(sys.argv)==1 and sys.stdin.isatty() else argv)
        folder=args.mixture.is_dir()
        if folder:
            group=_group(args.mixture,args.mixture_suffix)
            names=sorted(group)
            fs,x=_read_group(group,names)
        else:
            fs,x=read_wav(args.mixture)
            names=[str(i) for i in range(len(x))]
        y=None;m=None
        if args.estimates is not None:
            if args.estimates.is_dir()!=folder:
                raise ValueError("mixture and estimates must both be WAV files or both folders")
            if folder:
                eg=_group(args.estimates,args.estimate_suffix)
                if set(eg)!=set(names):
                    raise ValueError(f"unmatched stems: {sorted(set(eg)^set(names))}")
                ey,y=_read_group(eg,names)
            else:
                ey,y=read_wav(args.estimates)
            if ey!=fs:
                raise ValueError("sample rates must match")
        else:
            m=_load_masks(args.masks)
        targets=[]
        for t in args.refine_target:
            if t in names: targets.append(names.index(t))
            elif t.isdecimal() and int(t)<len(names): targets.append(int(t))
            else: raise ValueError(f"unknown target {t!r}, valid names: {names}")
        files=[args.output/f"{n}_postprocessed.wav" for n in names] if folder else [args.output/"cleaned.wav"]
        if any(f.exists() for f in files):
            raise ValueError("output file already exists; choose a different output directory")
        print(f"Channels: {', '.join(names)} | {fs} Hz | preset={args.preset}",flush=True)
        z=clean(x,y,masks=m,sample_rate=fs,mask_n_fft=args.mask_n_fft,mask_hop_length=args.mask_hop,
                preset=args.preset,alpha=args.alpha,beta=args.beta,min_gain=args.min_gain,n_fft=args.n_fft,
                block_seconds=args.block_seconds,overlap_seconds=args.overlap_seconds,
                refine_targets=targets,refine_mode=args.refine_mode)
        args.output.mkdir(parents=True,exist_ok=True)
        for i,f in enumerate(files):
            data=z[i] if folder else z.T
            wavfile.write(f,fs,data.astype(np.float32))
        if np.max(np.abs(z))>1:
            print("Warning: output peaks exceed 1.0; saved float32 unchanged, some players may clip.",file=sys.stderr)
        print(f"Wrote {len(files)} WAV file(s) to {args.output}")
        return 0
    except (ValueError,OSError,EOFError,RuntimeError,np.linalg.LinAlgError) as e:
        p.exit(2,f"cleanbleed: {e}\n")

if __name__=="__main__":
    raise SystemExit(main())
