"""Pretrained GIRNet / LDWT / CAE / cGANIR models: load in one line, run, fine-tune, save.

    import cleanbleed as cb
    model = cb.from_pretrained("girnet")          # downloads once, then cached
    y = model(x, sr)                               # + CleanBleed post-filter (default)
    y_raw = model(x, sr, postprocess="none")       # network output only
    model.finetune(mixtures, targets, sr, epochs=5)
    model.save_pretrained("my-girnet.pt")
    model = cb.from_pretrained("my-girnet.pt")

Requires ``torch`` (``pip install cleanbleed[torch]``).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

try:
    import torch
    from torch import nn
except ImportError as exc:  # pragma: no cover
    raise ImportError("Pretrained models need PyTorch: pip install 'cleanbleed[torch]'") from exc

from .audio import resample, validate_audio
from .hub import download, _REGISTRY
from .models import _segments
from .nn import GIRNetSeparator, GIRNetConfig, LDWTSeparator, LDWTConfig, CAESeparator, CAEConfig, CGANIRSeparator, CGANIRConfig

_OVERLAP = {"girnet": 0.25, "ldwt": 0.5, "cae": 0.25, "cganir": 0.25}
_CAE_WINDOW = 262144  # ~12 s at 22.05 kHz; the CAE is fully convolutional


def _input_gain(x, peak):
    if peak is None:
        return 1.0
    m = float(np.max(np.abs(x)))
    return peak / m if m > 1e-8 else 1.0


class CAEBank(nn.Module):
    """One single-mic CAE per stem; channel i of the input is processed by stems[i]."""

    def __init__(self, config: CAEConfig, stems):
        super().__init__()
        self.stems = list(stems)
        self.models = nn.ModuleDict({s: CAESeparator(config) for s in self.stems})

    def forward(self, x):
        if x.ndim != 3 or x.shape[1] != len(self.stems):
            raise ValueError(f"Expected (B,{len(self.stems)},T) for stems {self.stems}, got {tuple(x.shape)}")
        return torch.cat([self.models[s](x[:, i:i + 1]) for i, s in enumerate(self.stems)], dim=1)


def _build(meta, stems=None):
    arch, cfg = meta["architecture"], meta["config"]
    if arch == "girnet":
        return GIRNetSeparator(GIRNetConfig(**cfg))
    if arch == "ldwt":
        return LDWTSeparator(LDWTConfig(**cfg))
    if arch == "cae":
        return CAEBank(CAEConfig(**cfg), stems or meta["stems"])
    if arch == "cganir":
        return CGANIRSeparator(CGANIRConfig(**cfg))
    raise ValueError(f"Unknown architecture {arch!r}")


def _default_device():
    return "cuda" if torch.cuda.is_available() else "cpu"


class PretrainedModel:
    """A released (or fine-tuned) bleed-reduction network with NumPy-in/NumPy-out inference.

    Attributes: ``name``, ``architecture``, ``sample_rate`` (native rate of the
    network), ``channels`` (None: any number of tracks), ``stems`` (expected microphone order, or None if any
    order works), ``net`` (the underlying ``torch.nn.Module``), ``meta``.
    """

    def __init__(self, net: nn.Module, meta: dict, device=None):
        self.net = net
        self.meta = dict(meta)
        self.device = torch.device(device or _default_device())
        self.net.to(self.device).eval()

    # ------------------------------------------------------------------ loading
    @classmethod
    def from_pretrained(cls, name_or_path="girnet", *, stems=None, device=None, progress=True):
        """Load a released model by name (see ``cb.list_pretrained()``) or a saved ``.pt`` file.

        ``stems`` (CAE only) selects which per-stem models to use and in which
        microphone order, e.g. ``stems=["vocals"]`` for a single vocal mic.
        """
        name_or_path = str(name_or_path)
        if name_or_path in _REGISTRY["models"]:
            path = download(name_or_path, progress=progress)
        else:
            path = Path(name_or_path).expanduser()
            if not path.exists():
                raise FileNotFoundError(f"{name_or_path} is neither a released model "
                                        f"({', '.join(_REGISTRY['models'])}) nor a file")
        blob = torch.load(path, map_location="cpu", weights_only=True)
        meta, state = blob["meta"], blob["state_dict"]
        if meta["architecture"] == "cae":
            available = list(meta["stems"])
            stems = available if stems is None else ([stems] if isinstance(stems, str) else list(stems))
            missing = [s for s in stems if s not in available]
            if missing or not stems:
                raise ValueError(f"CAE stems must be chosen from {available}; got {stems}")
            state = {k: v for k, v in state.items() if k.split(".")[1] in stems}  # models.<stem>.*
            meta = {**meta, "stems": stems, "channels": len(stems)}
        elif stems is not None:
            raise ValueError("stems= only applies to CAE; GIRNet/LDWT inputs follow meta['stems']")
        net = _build(meta)
        net.load_state_dict(state, strict=True)
        return cls(net, meta, device)

    def save_pretrained(self, path):
        """Save weights + metadata; reload with ``cb.from_pretrained(path)``."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        state = {k: v.detach().cpu() for k, v in self.net.state_dict().items()}
        torch.save({"meta": self.meta, "state_dict": state}, path)
        return path

    # ---------------------------------------------------------------- properties
    name = property(lambda self: self.meta["name"])
    architecture = property(lambda self: self.meta["architecture"])
    sample_rate = property(lambda self: int(self.meta["sample_rate"]))
    channels = property(lambda self: None if self.meta.get("channels") is None else int(self.meta["channels"]))
    stems = property(lambda self: self.meta.get("stems"))
    segment_samples = property(lambda self: int(self.meta["segment_samples"]))

    @property
    def input_peak(self):
        """Joint input peak the network was trained at (GIRNet 0.98), or None to run at
        the input's own scale (LDWT, CAE: trained on unnormalised simulated mixtures).
        The output is always returned at the input's scale."""
        return self.meta.get("peak")

    @input_peak.setter
    def input_peak(self, value):
        self.meta["peak"] = None if value is None else float(value)

    def to(self, device):
        self.device = torch.device(device)
        self.net.to(self.device)
        return self

    def __repr__(self):
        stems = self.stems or (f"any {self.channels} tracks" if self.channels else "any tracks")
        return (f"PretrainedModel({self.name!r}, {self.architecture}, {self.sample_rate} Hz, "
                f"mics={stems}, device={self.device})")

    # ----------------------------------------------------------------- inference
    def _forward(self, x):
        out = self.net(x)
        if isinstance(out, dict):
            return out["estimate"], out["adjacency"]
        return out, None

    def predict(self, audio, sample_rate, *, return_graph=False):
        """Raw network estimate (no post-filter) at the input rate, length and scale."""
        x = validate_audio(audio)
        if self.channels is not None and len(x) != self.channels:
            order = f" in the order {self.stems}" if self.stems else ""
            raise ValueError(f"{self.name} expects {self.channels} synchronized tracks{order}; got {len(x)}")
        native = resample(x, sample_rate, self.sample_rate)
        gain = _input_gain(native, self.input_peak)
        graphs, intervals = [], []
        self.net.eval()

        def block(b):
            with torch.inference_mode():
                y, A = self._forward(torch.from_numpy(np.ascontiguousarray(b[None])).to(self.device))
            if A is not None:
                graphs.append(A[0].float().cpu().numpy())
            return y[0].float().cpu().numpy()

        def interval(start, end):
            intervals.append((start / self.sample_rate, min(end, native.shape[-1]) / self.sample_rate))

        window = _CAE_WINDOW if self.architecture == "cae" else self.segment_samples
        if self.architecture == "cae" and native.shape[-1] <= window:
            # The CAE decoder resizes globally to the input size: zero-padding to a
            # fixed window would change every output frame, so run short inputs whole.
            y = block(native * gain) / gain
        else:
            y = _segments(native * gain, window, block, _OVERLAP[self.architecture], interval) / gain
        y = resample(y, self.sample_rate, sample_rate)
        n = x.shape[-1]
        y = np.pad(y, ((0, 0), (0, max(0, n - y.shape[-1]))))[:, :n].astype(np.float32)
        if return_graph:
            A = np.stack(graphs) if graphs else None
            return y, A, np.asarray(intervals) if graphs else None
        return y

    def process(self, audio, sample_rate=None, *, postprocess="auto", postprocess_options=None):
        """Return a ``Result`` (cleaned audio, raw estimate, GIRNet bleed graph)."""
        from .pipeline import Separator
        return Separator(self, postprocess=postprocess,
                         postprocess_options=postprocess_options).process(audio, sample_rate)

    def debleed(self, audio, sample_rate=None, *, postprocess="auto", postprocess_options=None):
        return self.process(audio, sample_rate, postprocess=postprocess,
                            postprocess_options=postprocess_options).audio

    __call__ = debleed

    # ----------------------------------------------------------------- training
    def finetune(self, mixtures, targets, sample_rate=None, **options):
        """Fine-tune on paired (bleeding mixture, clean target) recordings.

        See ``cleanbleed.training.finetune`` for all options. Returns the
        per-epoch history; the best validation weights are kept.
        """
        from .training import finetune
        return finetune(self, mixtures, targets, sample_rate, **options)


def from_pretrained(name_or_path="girnet", **options) -> PretrainedModel:
    """Load a released or saved model in one line. See ``PretrainedModel.from_pretrained``."""
    return PretrainedModel.from_pretrained(name_or_path, **options)
