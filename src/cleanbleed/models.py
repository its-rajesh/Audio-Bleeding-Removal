"""Model registry: pretrained networks, built-in baselines and checkpoint adapters.

No random-weight fallbacks: a model either loads trained weights or fails.
"""
from dataclasses import dataclass
from pathlib import Path
from importlib import import_module
import sys
import tempfile
import zipfile
import numpy as np
from .audio import resample, validate_audio
from .dsp import kamir, spectral_subtraction, linear_unmix, ratio_mask


MUSIC = "music (close-mic multitrack, pop/rock stems)"
ANY = "any audio (signal-model baseline)"


@dataclass(frozen=True)
class ModelInfo:
    """name, status, description, input_mode ("single"/"multi"/"both"), channels
    (required track count or None), domain (what it was designed/trained for),
    stems (required microphone order or None), sample_rate (native rate or None)."""
    name: str
    status: str
    description: str
    input_mode: str = "both"
    channels: int | None = None
    domain: str = ANY
    stems: tuple | None = None
    sample_rate: int | None = None


_MODELS = {
    "kamir": ModelInfo("kamir", "built-in", "Training-free KAMIR-style spectral backfitting; returns its leakage matrix", "multi",
                       domain="music (close-mic multitrack, any instruments)"),
    "girnet": ModelInfo("girnet", "pretrained", "GIRNet convolutive model; returns predicted bleed graph", "multi", 4, MUSIC,
                        ("vocals", "drums", "bass", "other"), 44100),
    "girnet-2ch": ModelInfo("girnet-2ch", "pretrained", "GIRNet V4 channel-count model; bleed graph", "multi", 2, MUSIC, None, 44100),
    "girnet-3ch": ModelInfo("girnet-3ch", "pretrained", "GIRNet V4 channel-count model; bleed graph", "multi", 3, MUSIC, None, 44100),
    "ldwt": ModelInfo("ldwt", "pretrained", "Learnable PR-DWT U-Net", "multi", 3, MUSIC, ("vocals", "bass", "drums"), 22050),
    "cae": ModelInfo("cae", "pretrained", "Per-stem CAE magnitude mask; choose stems=[...] in mic order", "both", None, MUSIC,
                     ("vocals", "bass", "drums"), 22050),
    "cganir": ModelInfo("cganir", "pretrained", "cGAN magnitude-spectrogram U-Net, applied to each mic separately", "both", None, MUSIC,
                        None, 22050),
    "cganir-keras": ModelInfo("cganir-keras", "local checkpoint", "Legacy multichannel waveform Keras generator", "multi", None, MUSIC),
    "cganir_solo": ModelInfo("cganir_solo", "local checkpoint", "Solo vocal cGANIR dB spectrogram", "single", 1, MUSIC, ("vocals",)),
    "ldwt-keras": ModelInfo("ldwt-keras", "local checkpoint", "Legacy Keras LDWT checkpoint + upstream repo", "multi", None, MUSIC),
    "cae-keras": ModelInfo("cae-keras", "local checkpoint", "Legacy Keras nine-frame CAE checkpoint", "single", 1, MUSIC),
    "spectral_subtraction": ModelInfo("spectral_subtraction", "built-in", "Needs an interference-only interval; stationary interference", "single", 1),
    "ratio_mask": ModelInfo("ratio_mask", "built-in", "Cross-channel power-ratio heuristic; assumes comparable mic gains", "multi"),
    "linear_unmix": ModelInfo("linear_unmix", "built-in", "Needs a calibrated instantaneous mixing matrix", "multi"),
}
PRETRAINED = ("girnet", "girnet-2ch", "girnet-3ch", "ldwt", "cae", "cganir")
_CUSTOM = {}


def list_models(*, channels=None, input_mode=None):
    """Filter by available microphones; checkpoint-specific count is checked on inference."""
    if channels is not None and (not isinstance(channels, int) or channels < 1):
        raise ValueError("channels must be a positive integer")
    if input_mode not in (None, "single", "multi"):
        raise ValueError("input_mode must be single or multi")
    if channels is not None:
        mode = "single" if channels == 1 else "multi"
        if input_mode is not None and input_mode != mode:
            raise ValueError("channels and input_mode disagree")
        input_mode = mode
    return tuple(m for m in _MODELS.values()
                 if (input_mode is None or m.input_mode in (input_mode, "both"))
                 and (channels is None or m.channels in (None, channels)))


def check_model_input(name, channels):
    info = _MODELS.get(name.lower()) if isinstance(name, str) else None
    if info is not None and info not in list_models(channels=channels):
        raise ValueError(f"{name} requires {info.input_mode}-microphone input; got {channels} track(s)")


def register_model(name, factory, description="User-provided model", *, input_mode="both"):
    """Register a factory(**options) -> callable(audio, sample_rate) -> audio."""
    key = name.lower()
    if key in _MODELS:
        raise ValueError(f"Model already registered: {key}")
    if not callable(factory):
        raise TypeError("factory must be callable")
    if input_mode not in ("single", "multi", "both"):
        raise ValueError("Invalid input_mode")
    _CUSTOM[key] = factory
    _MODELS[key] = ModelInfo(key, "registered", description, input_mode)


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


def _segments(audio, window, fn, overlap=0.25, on_window=None):
    if window < 4 or not 0 <= overlap < 1:
        raise ValueError("Invalid model window or overlap")
    n = audio.shape[-1]
    if n <= window:
        block = np.pad(audio, ((0, 0), (0, window-n)))
        y = validate_audio(fn(block))
        if on_window is not None:
            on_window(0, n)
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
        if on_window is not None:
            on_window(start, start+window)
        if y.shape != b.shape:
            raise ValueError(f"Model returned {y.shape}, expected {b.shape}")
        out[:, start:start+window] += taper*y
        weight[start:start+window] += taper
    return (out / weight).astype(np.float32)


def _rate_wrapper(audio, sr, native_sr, window, fn, overlap, on_window=None):
    native = resample(audio, sr, native_sr)
    y = _segments(native, window, fn, overlap, on_window)
    y = resample(y, native_sr, sr)
    n = audio.shape[-1]
    if y.shape[-1] < n:
        y = np.pad(y, ((0, 0), (0, n-y.shape[-1])))
    return y[:, :n]


def _ldwt(checkpoint=None, repo_path=None, levels=2, native_sr=22050,
          segment_samples=220448, channels=3, overlap=.25, model_options=None):
    path = _checkpoint(checkpoint)
    try:
        import tensorflow as tf
        mod = _source_import("iprdwt", repo_path)
    except ImportError as exc:
        raise ImportError("Install cleanbleed[ldwt-keras] and provide the LDWT repository as repo_path") from exc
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
        raise ImportError("Install cleanbleed[cganir-keras] to use the Keras generator") from exc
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


def _solo_keras(checkpoint=None, *, variant, native_sr=22050, n_fft=2048,
                hop=512, batch_size=16, db_ref=1.0, top_db=80.0,
                phase="mixture", overlap=.25):
    """Explicit mono spectrogram adapter; match training preprocessing."""
    path = _checkpoint(checkpoint)
    try:
        import tensorflow as tf
        import librosa
    except ImportError as exc:
        raise ImportError("Install cleanbleed[solo] for solo CAE/cGANIR") from exc
    model = tf.keras.models.load_model(path, compile=False)
    shape = model.input_shape
    f = n_fft//2+1
    if not isinstance(shape, tuple) or len(shape)!=4 or shape[-1]!=1 or model.output_shape!=shape:
        raise ValueError("Expected matching Keras (B,F,T,1) input and output shapes")
    if variant=="cae" and shape[1:]!=(3*f,3,1):
        raise ValueError("CAE expects grouped nine-frame spectrogram windows (B,3F,3,1)")
    if variant=="cganir_solo" and (shape[1]!=f or shape[2] is None or shape[2]<2):
        raise ValueError("Solo cGANIR expects (B,F,frames,1)")
    if phase not in ("mixture","griffinlim") or not 0<=overlap<1 or batch_size<1 or db_ref<=0:
        raise ValueError("Invalid phase, overlap, batch size, or dB reference")
    def infer(x,sr):
        if len(x)!=1:
            raise ValueError("Solo model requires one target microphone")
        native=resample(x,sr,native_sr)[0]
        z=librosa.stft(native,n_fft=n_fft,hop_length=hop)
        mag=np.abs(z)
        n=mag.shape[-1]
        if variant=="cae":
            frames=9
            step=1
        else:
            frames=int(shape[2])
            step=max(1,round(frames*(1-overlap)))
        padded=np.pad(mag,((0,0),(0,max(0,frames-n))))
        starts=list(range(0,padded.shape[1]-frames+1,step))
        if starts[-1]!=padded.shape[1]-frames:
            starts.append(padded.shape[1]-frames)
        accum=np.zeros_like(padded,dtype=np.float64)
        count=np.zeros(padded.shape[1])
        for i in range(0,len(starts),batch_size):
            group=starts[i:i+batch_size]
            blocks=np.stack([padded[:,j:j+frames] for j in group])
            if variant=="cae":
                inp=np.concatenate([blocks[:,:,k:k+3] for k in (0,3,6)],axis=1)
            else:
                inp=np.stack([librosa.amplitude_to_db(b,ref=db_ref,top_db=top_db) for b in blocks])
            pred=np.asarray(model(inp[...,None],training=False))[...,0]
            if pred.shape!=inp.shape or not np.isfinite(pred).all():
                raise ValueError("Invalid solo model output")
            if variant=="cae":
                pred=np.concatenate(np.split(pred,3,axis=1),axis=-1)
                pred=np.maximum(pred,0)
            else:
                pred=librosa.db_to_amplitude(pred,ref=db_ref)
            for j,b in zip(group,pred):
                accum[:,j:j+frames]+=b
                count[j:j+frames]+=1
        est=(accum/count)[:,:n]
        if phase=="griffinlim":
            y=librosa.griffinlim(est,hop_length=hop,n_fft=n_fft,length=len(native),random_state=0)
        else:
            y=librosa.istft(est*np.exp(1j*np.angle(z)),hop_length=hop,n_fft=n_fft,length=len(native))
        y=resample(y[None].astype(np.float32),native_sr,sr)
        return np.pad(y,((0,0),(0,max(0,x.shape[-1]-y.shape[-1]))))[:,:x.shape[-1]]
    return infer


def load_model(name, **options):
    """Return a callable accepting (channels, samples) and sample rate."""
    name = name.lower()
    if name == "kamir":
        chunk_seconds = options.pop("chunk_seconds", 30.0)
        if chunk_seconds is not None and chunk_seconds <= 0:
            raise ValueError("chunk_seconds must be positive or None")
        n_fft = options.get("n_fft", 8192)

        def predict_with_graph(audio, sr):
            check_model_input(name, len(audio))
            window = audio.shape[-1] if chunk_seconds is None else max(4, round(chunk_seconds*sr))
            infos, intervals = [], []
            def run(b):
                y, info = kamir(b, return_leakage=True, **options)
                infos.append(info)
                return y
            if audio.shape[-1] <= window:
                y = run(audio)
                intervals.append((0.0, audio.shape[-1] / sr))
            else:
                y = _segments(audio, window, run, overlap=.15,
                              on_window=lambda a, b: intervals.append((a / sr, min(b, audio.shape[-1]) / sr)))
            E = np.stack([i["energy"] for i in infos])               # W,C,C
            shares = E / np.maximum(E.sum(axis=-1, keepdims=True), 1e-20)
            total = E.sum(axis=0)
            A = total / np.maximum(total.sum(axis=-1, keepdims=True), 1e-20)
            off = total - np.diag(np.diag(total))
            with np.errstate(divide="ignore", invalid="ignore"):
                sir = 10 * np.log10(np.diag(total) / off.sum(axis=-1))
            freqs = np.fft.rfftfreq(n_fft, 1 / sr)
            extra = {"kind": "kamir_energy_share", "A": A, "estimated_input_sir_db": sir,
                     "leakage_per_frequency": np.mean([i["leakage"] for i in infos], axis=0),
                     "frequencies_hz": freqs[:infos[0]["leakage"].shape[-1]]}
            return y, shares, np.asarray(intervals), extra

        def infer(audio, sr):
            return predict_with_graph(audio, sr)[0]
        infer.predict_with_graph = predict_with_graph
        return infer
    # Explicit callable allows the real upstream preprocessing of any model.
    predictor = options.pop("predictor", None)
    if predictor is not None:
        if not callable(predictor) or options:
            raise ValueError("predictor must be callable and configured externally")
        return predictor
    if name == "spectral_subtraction":
        return lambda x, sr: spectral_subtraction(x, sr, **options)
    if name == "ratio_mask":
        return lambda x, sr: ratio_mask(x, **options)
    if name == "linear_unmix":
        return lambda x, sr: linear_unmix(x, **options)
    if name in PRETRAINED:
        from .pretrained import from_pretrained
        checkpoint = options.pop("checkpoint", None)
        return from_pretrained(checkpoint or name, **options)
    if name == "cae-keras":
        return _solo_keras(variant="cae", **options)
    if name == "cganir_solo":
        return _solo_keras(variant=name, **options)
    if name == "ldwt-keras":
        return _ldwt(**options)
    if name == "cganir-keras":
        return _cganir(**options)
    if name in _CUSTOM:
        return _CUSTOM[name](**options)
    raise ValueError(f"Unknown model: {name}")
