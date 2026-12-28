"""Model registry and explicit checkpoint adapters; no random-weight fallbacks."""
from dataclasses import dataclass
from pathlib import Path
from importlib import import_module
import sys
import tempfile
import zipfile
import numpy as np
from .audio import resample, validate_audio
from .dsp import kamir


@dataclass(frozen=True)
class ModelInfo:
    name: str
    status: str
    description: str


_MODELS = {
    "kamir": ModelInfo("kamir", "built-in", "Training-free KAMIR-style spectral backfitting"),
    "girnet": ModelInfo("girnet", "local checkpoint", "GIRNet V4 PyTorch, four ordered channels; upstream checkout and compatible checkpoint"),
    "ldwt": ModelInfo("ldwt", "local checkpoint", "Learnable DWT TensorFlow, three ordered channels; upstream checkout and compatible checkpoint"),
    "cganir": ModelInfo("cganir", "local checkpoint", "cGANIR multichannel waveform Keras generator; compatible checkpoint required"),
}
_CUSTOM = {}


def list_models():
    return tuple(_MODELS.values())


def register_model(name, factory, description="User-provided model"):
    """Register a factory(**options) -> callable(audio, sample_rate) -> audio."""
    key = name.lower()
    if key in _MODELS:
        raise ValueError(f"Model already registered: {key}")
    if not callable(factory):
        raise TypeError("factory must be callable")
    _CUSTOM[key] = factory
    _MODELS[key] = ModelInfo(key, "registered", description)


def _source_import(module, repo_path):
    if repo_path is not None:
        p = Path(repo_path).resolve()
        if not p.is_dir():
            raise FileNotFoundError(p)
        # Explicit opt-in to import user-selected local research code.
        sys.path.insert(0, str(p))
        try:
            result = import_module(module)
            if not Path(result.__file__).resolve().is_relative_to(p):
                raise ImportError(f"{module} was already imported from a different checkout")
            return result
        finally:
            sys.path.remove(str(p))
    return import_module(module)


def _checkpoint(path):
    if path is None:
        raise ValueError("A trained checkpoint path is required; weights are not bundled")
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(p)
    return str(p)


def _segments(audio, window, fn, overlap=0.25):
    if window < 4 or not 0 <= overlap < 1:
        raise ValueError("Invalid model window or overlap")
    n = audio.shape[-1]
    if n <= window:
        block = np.pad(audio, ((0, 0), (0, window-n)))
        y = validate_audio(fn(block))
        if y.shape != block.shape:
            raise ValueError(f"Model returned {y.shape}, expected {block.shape}")
        return y[:, :n]
    step = max(1, round(window * (1-overlap)))
    starts = list(range(0, n-window+1, step))
    if starts[-1] != n-window:
        starts.append(n-window)
    out = np.zeros(audio.shape, dtype=np.float64)
    weight = np.zeros(n, dtype=np.float64)
    taper = np.maximum(np.hanning(window), 1e-3)
    for start in starts:
        b = audio[:, start:start+window]
        y = validate_audio(fn(b))
        if y.shape != b.shape:
            raise ValueError(f"Model returned {y.shape}, expected {b.shape}")
        out[:, start:start+window] += taper*y
        weight[start:start+window] += taper
    return (out / weight).astype(np.float32)


def _rate_wrapper(audio, sr, native_sr, window, fn, overlap):
    native = resample(audio, sr, native_sr)
    y = _segments(native, window, fn, overlap)
    y = resample(y, native_sr, sr)
    n = audio.shape[-1]
    if y.shape[-1] < n:
        y = np.pad(y, ((0, 0), (0, n-y.shape[-1])))
    return y[:, :n]


def _girnet(checkpoint=None, repo_path=None, device="cpu", overlap=.25):
    path = _checkpoint(checkpoint)
    try:
        import torch
        mod = _source_import("girnet.model", repo_path)
    except ImportError as exc:
        raise ImportError("Install cleanbleed[girnet] and provide the GIRNet repository as repo_path") from exc
    state = torch.load(path, map_location=device, weights_only=True)
    model = mod.GIRNetSeparator(mod.ModelConfig(**state["model_config"])).to(device)
    model.load_state_dict(state["model"], strict=True)
    model.eval()

    def infer(x, sr):
        if x.shape[0] != model.config.channels:
            raise ValueError(f"GIRNet checkpoint expects {model.config.channels} ordered tracks")
        def block(b):
            with torch.inference_mode():
                return model(torch.from_numpy(b[None]).to(device))["estimate"][0].cpu().numpy()
        return _rate_wrapper(x, sr, 44100, 220500, block, overlap)
    return infer


def _ldwt(checkpoint=None, repo_path=None, levels=2, native_sr=22050,
          segment_samples=220448, channels=3, overlap=.25, model_options=None):
    path = _checkpoint(checkpoint)
    try:
        import tensorflow as tf
        mod = _source_import("iprdwt", repo_path)
    except ImportError as exc:
        raise ImportError("Install cleanbleed[ldwt] and provide the LDWT repository as repo_path") from exc
    custom = {name: getattr(mod, name) for name in
              ("MatchTimeLen", "SplitChannels", "UpsampleTo", "PRDWT1D", "PRIDWT1D")}
    def relink(model):
        for i in range(levels):
            model.get_layer(f"pridwt_{i}").set_dwt(model.get_layer(f"prdwt_{i}"))
        return model

    try:
        loaded = tf.keras.models.load_model(path, custom_objects=custom, compile=False)
        base = getattr(loaded, "base", None)
        model = relink(loaded if base is None else base)
    except Exception as exc:
        # Upstream TwoStageTrainer checkpoints store trainable weights under
        # a base/ prefix. Rebuild only with explicitly supplied architecture.
        if model_options is None:
            raise RuntimeError("LDWT checkpoint needs the upstream base export or "
                               "explicit model_options matching the training configuration") from exc
        required = {"filter_length", "pr_shifts", "pr_lambda", "pr_dc_lambda",
                    "pr_nyq_lambda", "unet_depth", "base_filters"}
        if set(model_options) != required:
            raise ValueError(f"LDWT wrapped checkpoint model_options must specify exactly {sorted(required)}")
        model = mod.build_pr_dwt_unet(time_length=segment_samples, channels=channels,
                                     levels=levels, return_taps=False, **model_options)
        model(tf.zeros((1, channels, segment_samples), dtype=tf.float32), training=False)
        relink(model)
        # Restore the exact weights member only, never arbitrary ZIP paths.
        with tempfile.TemporaryDirectory(prefix="cleanbleed-ldwt-") as d:
            weights = Path(d)/"model.weights.h5"
            if Path(path).is_dir():
                weights = Path(path)/"model.weights.h5"
            else:
                with zipfile.ZipFile(path) as archive:
                    weights.write_bytes(archive.read("model.weights.h5"))
            try:
                model.load_weights(str(weights))
            except Exception:
                class BaseWrapper(tf.keras.Model):
                    def __init__(self, base):
                        super().__init__(name="Trainer_StageB")
                        self.base = base
                    def call(self, x, training=False):
                        return self.base(x, training=training)
                wrapper = BaseWrapper(model)
                wrapper(tf.zeros((1, channels, segment_samples), dtype=tf.float32), training=False)
                wrapper.load_weights(str(weights))
            relink(model)
    def infer(x, sr):
        if x.shape[0] != channels:
            raise ValueError(f"LDWT checkpoint expects {channels} ordered tracks")
        def block(b):
            out = model(b[None], training=False)
            if isinstance(out, (list, tuple)):
                out = out[0]
            return np.asarray(out)[0]
        return _rate_wrapper(x, sr, native_sr, segment_samples, block, overlap)
    return infer


def _cganir(checkpoint=None, native_sr=22050, overlap=.25):
    """Adapter for the multichannel waveform generator in cGANIR_modified.py.

    The original training code adds a trailing singleton dimension to
    (B,C,T). Spectrogram-only vocal generators are not supported by this adapter.
    """
    path = _checkpoint(checkpoint)
    try:
        import tensorflow as tf
    except ImportError as exc:
        raise ImportError("Install cleanbleed[cganir] to use the Keras generator") from exc
    generator = tf.keras.models.load_model(path, compile=False)
    shape = generator.input_shape
    if (not isinstance(shape, tuple) or len(shape) != 4 or
            shape[1] is None or shape[2] is None or shape[3] != 1 or
            generator.output_shape != shape or shape[1] < 2):
        raise ValueError("Expected a multichannel waveform generator with input/output (B,C,T,1)")
    channels, window = int(shape[1]), int(shape[2])
    def infer(x, sr):
        if x.shape[0] != channels:
            raise ValueError(f"cGANIR checkpoint expects {channels} ordered tracks")
        def block(b):
            out = np.asarray(generator(b[None, ..., None], training=False))
            if out.shape != (1, channels, window, 1):
                raise ValueError(f"Unexpected cGANIR output shape: {out.shape}")
            return out[0, ..., 0]
        return _rate_wrapper(x, sr, native_sr, window, block, overlap)
    return infer


def load_model(name, **options):
    """Return a callable accepting (channels, samples) and sample rate."""
    name = name.lower()
    if name == "kamir":
        chunk_seconds = options.pop("chunk_seconds", 30.0)
        if chunk_seconds is not None and chunk_seconds <= 0:
            raise ValueError("chunk_seconds must be positive or None")
        def infer(audio, sr):
            window = audio.shape[-1] if chunk_seconds is None else max(4, round(chunk_seconds*sr))
            if audio.shape[-1] <= window:
                return kamir(audio, **options)
            return _segments(audio, window, lambda b: kamir(b, **options), overlap=.15)
        return infer
    # Explicit callable allows the real upstream preprocessing of any model.
    predictor = options.pop("predictor", None)
    if predictor is not None:
        if not callable(predictor) or options:
            raise ValueError("predictor must be callable and configured externally")
        return predictor
    if name == "girnet":
        return _girnet(**options)
    if name == "ldwt":
        return _ldwt(**options)
    if name == "cganir":
        return _cganir(**options)
    if name in _CUSTOM:
        return _CUSTOM[name](**options)
    raise ValueError(f"Unknown model: {name}")
