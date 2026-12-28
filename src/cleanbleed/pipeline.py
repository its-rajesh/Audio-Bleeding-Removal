"""Unified audio -> model -> optional postprocessor -> output."""
from dataclasses import dataclass
import numpy as np
from .audio import validate_audio, load_audio, save_audio
from .dsp import residual_mask
from .models import load_model, check_model_input


@dataclass
class Result:
    audio: np.ndarray
    sample_rate: int
    model: str
    postprocess: str
    raw_estimate: np.ndarray
    bleed_A: np.ndarray | None = None
    bleed_A_windows: np.ndarray | None = None
    bleed_A_times: np.ndarray | None = None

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



def _resolve_audio(audio, sample_rate):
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
    return x, int(sample_rate)


class Separator:
    """Reusable bleed-reduction model and optional postprocessor.

    The backend is initialized once, so repeated calls reuse the loaded model.
    Input and output arrays are ordered (channels, samples). The constructor
    never substitutes random weights for a missing trained checkpoint.

    Parameters
    ----------
    model : str or callable
        Registered model name, or a callable (audio, sample_rate) -> audio.
    model_options : dict, optional
        Model factory options, including any required checkpoint.
    postprocess : {"none", "residual"}
        Optional postprocessing method; disabled by default.
    postprocess_options : dict, optional
        Configuration for the selected postprocessor.
    """

    def __init__(self, model="kamir", *, model_options=None,
                 postprocess="none", postprocess_options=None):
        self.model = model if isinstance(model, str) else getattr(model, "__name__", "custom")
        self.postprocess = postprocess
        self.postprocess_options = dict(postprocess_options or {})
        self._predict = load_model(model, **(model_options or {})) if isinstance(model, str) else model
        if not callable(self._predict):
            raise TypeError("Model must provide a callable predictor")

    def process(self, audio, sr=None):
        """Return a Result containing cleaned and raw estimates plus sample rate."""
        x, sr = _resolve_audio(audio, sr)
        check_model_input(self.model, len(x))
        graph = getattr(self._predict, "predict_with_graph", None)
        A = times = None
        if graph is None:
            y = validate_audio(self._predict(x, sr))
        else:
            y, A, times = graph(x, sr)
            y = validate_audio(y)
        if y.shape != x.shape:
            raise ValueError(f"Model output must be {x.shape}, got {y.shape}")
        out = postprocess_audio(x, y, method=self.postprocess, **self.postprocess_options)
        return Result(out, sr, self.model, self.postprocess, y,
                      None if A is None else A.mean(axis=0), A, times)

    def debleed(self, audio, sr=None):
        """Return cleaned waveform as (channels, samples), preserving order."""
        return self.process(audio, sr).audio

    def __call__(self, audio, sr=None):
        return self.debleed(audio, sr)


def clean(audio, sample_rate=None, *, model="kamir", model_options=None,
          postprocess="none", postprocess_options=None):
    """Process an array or ordered audio files and return a rich Result.

    For repeated inference, construct a Separator once instead.
    """
    return Separator(model, model_options=model_options, postprocess=postprocess,
                     postprocess_options=postprocess_options).process(audio, sample_rate)


def debleed(audio, sr=None, *, model="kamir", model_options=None,
            postprocess="none", postprocess_options=None):
    """Return a finite, ordered waveform array after bleed reduction.

    Pass a (channels, samples) array and its sample rate, or an ordered list
    of mono files / a multichannel file. For file input, the native rate is
    preserved. Use clean() when raw estimates and provenance are needed.
    """
    return clean(audio, sr, model=model, model_options=model_options,
                 postprocess=postprocess, postprocess_options=postprocess_options).audio
