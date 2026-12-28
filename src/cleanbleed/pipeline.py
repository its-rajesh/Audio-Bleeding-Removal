"""Unified audio -> model -> optional postprocessor -> output."""
from dataclasses import dataclass
import numpy as np
from .audio import validate_audio, load_audio, save_audio
from .dsp import residual_mask
from .models import load_model


@dataclass
class Result:
    audio: np.ndarray
    sample_rate: int
    model: str
    postprocess: str
    raw_estimate: np.ndarray

    def save(self, path):
        save_audio(path, self.audio, self.sample_rate)


def postprocess_audio(mixture, estimate, *, method="none", **options):
    x, y = validate_audio(mixture), validate_audio(estimate)
    if x.shape != y.shape:
        raise ValueError("Estimate must match the mixture shape")
    if method == "none":
        if options:
            raise ValueError("No postprocessing options are used by method=none")
        return y.copy()
    if method == "residual":
        return validate_audio(residual_mask(x, y, **options))
    raise ValueError(f"Unknown postprocessing method: {method}")


def clean(audio, sample_rate=None, *, model="kamir", model_options=None,
          postprocess="none", postprocess_options=None):
    """Process an array or ordered WAV files; sample_rate is required for arrays."""
    if isinstance(audio, np.ndarray):
        x = validate_audio(audio)
        if sample_rate is None:
            raise ValueError("sample_rate is required for array input")
    else:
        x, sr = load_audio(audio)
        if sample_rate is not None and sample_rate != sr:
            raise ValueError("Explicit sample rate does not match files")
        sample_rate = sr
    if not isinstance(sample_rate, (int, np.integer)) or sample_rate <= 0:
        raise ValueError("sample_rate must be a positive integer")
    fn = load_model(model, **(model_options or {})) if isinstance(model, str) else model
    y = validate_audio(fn(x, int(sample_rate)))
    if y.shape != x.shape:
        raise ValueError(f"Model output must be {x.shape}, got {y.shape}")
    out = postprocess_audio(x, y, method=postprocess, **(postprocess_options or {}))
    return Result(out, int(sample_rate), model if isinstance(model, str) else getattr(model, "__name__", "custom"),
                  postprocess, y)
