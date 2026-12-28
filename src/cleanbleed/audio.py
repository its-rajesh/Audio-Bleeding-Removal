"""Synchronized, ordered mono microphone tracks. Arrays use (channels, samples)."""
from pathlib import Path
from math import gcd
import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly


def validate_audio(audio):
    x = np.asarray(audio)
    if x.ndim != 2 or x.shape[0] < 2 or x.shape[1] < 2:
        raise ValueError("Expected at least two synchronized microphone tracks: (channels, samples)")
    if not np.issubdtype(x.dtype, np.number) or np.iscomplexobj(x):
        raise ValueError("Audio must be real-valued")
    if not np.all(np.isfinite(x)):
        raise ValueError("Audio contains NaN or infinity")
    return x.astype(np.float32, copy=False)


def _read(path):
    path = Path(path)
    if path.suffix.lower() == ".wav":
        sr, x = wavfile.read(path)
        if np.issubdtype(x.dtype, np.unsignedinteger):
            scale = (np.iinfo(x.dtype).max + 1) / 2
            x = (x.astype(np.float64) - scale) / scale
        elif np.issubdtype(x.dtype, np.signedinteger):
            x = x.astype(np.float64) / -int(np.iinfo(x.dtype).min)
        return int(sr), np.asarray(x, dtype=np.float32)
    try:
        import soundfile as sf
    except ImportError as exc:
        raise ImportError("Install cleanbleed[audio] to read non-WAV files") from exc
    x, sr = sf.read(path, dtype="float32")
    return sr, x


def load_audio(paths):
    """Read a multichannel file or an explicit ordered list of equal-length mono files."""
    if isinstance(paths, (str, Path)):
        paths = [paths]
    paths = list(paths)
    if not paths:
        raise ValueError("No input audio files")
    items = [_read(p) for p in paths]
    sr = items[0][0]
    if any(fs != sr for fs, _ in items):
        raise ValueError("All input tracks must have the same sample rate")
    if len(items) == 1:
        x = items[0][1]
        if x.ndim != 2:
            raise ValueError("A single input must be multichannel")
        return validate_audio(x.T), sr
    if any(x.ndim != 1 for _, x in items):
        raise ValueError("When multiple files are supplied, each must be mono")
    if len({len(x) for _, x in items}) != 1:
        raise ValueError("Tracks have different lengths; synchronize them before processing")
    return validate_audio(np.stack([x for _, x in items])), sr


def save_audio(path, audio, sample_rate):
    """Write one floating-point multichannel WAV; no peak normalization or clipping."""
    x = validate_audio(audio)
    path = Path(path)
    if path.suffix.lower() != ".wav":
        raise ValueError("Output must be WAV")
    path.parent.mkdir(parents=True, exist_ok=True)
    wavfile.write(path, int(sample_rate), x.T)


def resample(audio, source_rate, target_rate):
    if source_rate == target_rate:
        return audio
    d = gcd(int(source_rate), int(target_rate))
    return resample_poly(audio, target_rate // d, source_rate // d, axis=-1).astype(np.float32)


def load(paths):
    """Load synchronized microphone recordings as (audio, sr).

    The native sampling rate and channel order are preserved; no mono downmix.
    """
    return load_audio(paths)


def save(path, audio, sr):
    """Save an ordered (channels, samples) array as floating-point WAV."""
    return save_audio(path, audio, sr)
