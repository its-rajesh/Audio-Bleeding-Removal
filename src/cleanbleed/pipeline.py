"""Unified audio -> model -> post-filter -> output.

The CleanBleed post-filter is applied by default (``postprocess="auto"``)
whenever there are at least two tracks; pass ``postprocess="none"`` to disable.
"""
from dataclasses import dataclass
import numpy as np
from .audio import validate_audio, load_audio, save_audio
from .dsp import residual_mask
from .postfilter import cleanbleed_postfilter
from .models import load_model, check_model_input


@dataclass
class Result:
    """Output of a model run.

    bleed_A is a reference-free interference matrix (receiver i, source j) when
    the model provides one; bleed_A_kind says which:
      * "girnet_learned_edge": GIRNet's predicted graph, sigmoid edge strengths in
        [0, 1], zero diagonal, unweighted mean over 5-s windows; a learned quantity,
        not calibrated energy.
      * "kamir_energy_share": KAMIR's fitted interference model, energy share of
        source j in microphone i (rows sum to 1, diagonal = own source), the same
        convention as the reference-based ``sir_b(...).B``. bleed_info holds
        ``estimated_input_sir_db`` and ``leakage_per_frequency`` (C, C, F).
    """
    audio: np.ndarray
    sample_rate: int
    model: str
    postprocess: str
    raw_estimate: np.ndarray
    bleed_A: np.ndarray | None = None
    bleed_A_windows: np.ndarray | None = None
    bleed_A_times: np.ndarray | None = None
    bleed_A_kind: str | None = None
    bleed_info: dict | None = None

    def save(self, path):
        save_audio(path, self.audio, self.sample_rate)


POSTPROCESSORS = ("auto", "cleanbleed", "residual", "none")


def resolve_postprocess(method, channels):
    """'auto' -> 'cleanbleed' for >= 2 tracks, else 'none'."""
    if method not in POSTPROCESSORS:
        raise ValueError(f"Unknown postprocessing method {method!r}; choose from {POSTPROCESSORS}")
    if method == "auto":
        return "cleanbleed" if channels >= 2 else "none"
    return method


def postprocess_audio(mixture, estimate, *, method="cleanbleed", sample_rate=None, **options):
    """Apply a post-processor to a model estimate of the same shape as the mixture.

    cleanbleed : training-free model-guided MWF + spatial post-filter (>= 2 tracks;
        options preset in {"spatial", "extra", "maximum"}, alpha, beta, min_gain,
        n_fft, block_seconds, overlap_seconds). Needs ``sample_rate``.
    residual : experimental single-pass spectral residual attenuation.
    none / auto : identity / cleanbleed when possible.
    """
    x, y = validate_audio(mixture), validate_audio(estimate)
    if x.shape != y.shape:
        raise ValueError("Estimate must match the mixture shape")
    method = resolve_postprocess(method, len(x))
    if method == "none":
        if options:
            raise ValueError("No postprocessing options are used by method=none")
        return y.copy()
    if method == "residual":
        return validate_audio(residual_mask(x, y, **options))
    if sample_rate is None:
        raise ValueError("sample_rate is required for the CleanBleed post-filter")
    if len(x) < 2:
        raise ValueError("The CleanBleed post-filter needs at least two tracks; use postprocess='none'")
    return validate_audio(cleanbleed_postfilter(x, y, int(sample_rate), **options))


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


class _GraphPredictor:
    """Adapter exposing GIRNet's predicted bleed graph to the Separator."""

    def __init__(self, network):
        self.network = network

    def __call__(self, x, sr):
        return self.network.predict(x, sr)

    def predict_with_graph(self, x, sr):
        y, A, times = self.network.predict(x, sr, return_graph=True)
        return y, A, times, {"kind": "girnet_learned_edge"}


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
    postprocess : {"auto", "cleanbleed", "residual", "none"}
        "auto" (default) applies the CleanBleed post-filter to multitrack input.
    postprocess_options : dict, optional
        Configuration for the selected postprocessor.
    """

    def __init__(self, model="kamir", *, model_options=None,
                 postprocess="auto", postprocess_options=None):
        resolve_postprocess(postprocess, 2)
        self.postprocess = postprocess
        self.postprocess_options = dict(postprocess_options or {})
        backend = load_model(model, **(model_options or {})) if isinstance(model, str) else model
        if hasattr(backend, "predict") and hasattr(backend, "meta"):   # PretrainedModel
            self.model = backend.name
            self.network = backend
            self._predict = backend.predict
            if backend.architecture == "girnet":
                self._predict = _GraphPredictor(backend)
        else:
            self.model = model if isinstance(model, str) else getattr(model, "__name__", "custom")
            self.network = None
            self._predict = backend
        if not callable(self._predict):
            raise TypeError("Model must provide a callable predictor")

    def process(self, audio, sr=None):
        """Return a Result containing cleaned and raw estimates plus sample rate."""
        x, sr = _resolve_audio(audio, sr)
        check_model_input(self.model, len(x))
        graph = getattr(self._predict, "predict_with_graph", None)
        A = times = None
        info = {}
        if graph is None:
            y = validate_audio(self._predict(x, sr))
        else:
            out = graph(x, sr)
            y, A, times = out[:3]
            info = dict(out[3]) if len(out) > 3 else {}
            y = validate_audio(y)
        if y.shape != x.shape:
            raise ValueError(f"Model output must be {x.shape}, got {y.shape}")
        method = resolve_postprocess(self.postprocess, len(x))
        options = self.postprocess_options if method != "none" else {}
        out = postprocess_audio(x, y, method=method, sample_rate=sr, **options)
        summary = info.pop("A", None)
        if summary is None and A is not None:
            summary = A.mean(axis=0)
        kind = info.pop("kind", None if A is None else "learned_graph")
        return Result(out, sr, self.model, method, y, summary, A, times, kind, info or None)

    def debleed(self, audio, sr=None):
        """Return cleaned waveform as (channels, samples), preserving order."""
        return self.process(audio, sr).audio

    def __call__(self, audio, sr=None):
        return self.debleed(audio, sr)


def _auto_variant(model, channels):
    """model='girnet' with 2 or 3 tracks selects the channel-count GIRNet."""
    if isinstance(model, str) and model.lower() == "girnet" and channels in (2, 3):
        return f"girnet-{channels}ch"
    return model


def clean(audio, sample_rate=None, *, model="kamir", model_options=None,
          postprocess="auto", postprocess_options=None):
    """Process an array or ordered audio files and return a rich Result.

    For repeated inference, construct a Separator (or ``from_pretrained``) once instead.
    """
    x, sr = _resolve_audio(audio, sample_rate)
    return Separator(_auto_variant(model, len(x)), model_options=model_options, postprocess=postprocess,
                     postprocess_options=postprocess_options).process(x, sr)


def debleed(audio, sr=None, *, model="kamir", model_options=None,
            postprocess="auto", postprocess_options=None):
    """Return a finite, ordered waveform array after bleed reduction.

    Pass a (channels, samples) array and its sample rate, or an ordered list
    of mono files / a multichannel file. For file input, the native rate is
    preserved. Use clean() when raw estimates and provenance are needed.
    """
    return clean(audio, sr, model=model, model_options=model_options,
                 postprocess=postprocess, postprocess_options=postprocess_options).audio
