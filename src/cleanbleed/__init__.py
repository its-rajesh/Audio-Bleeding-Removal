"""CleanBleed: microphone bleed reduction with pretrained models, post-filtering,
fine-tuning and reference-based evaluation.

    import cleanbleed as cb
    x, sr = cb.load(["vocals.wav", "drums.wav", "bass.wav", "other.wav"])
    y = cb.debleed(x, sr, model="girnet")        # pretrained GIRNet + CleanBleed post-filter

    model = cb.from_pretrained("girnet")          # reusable, fine-tunable
    model.finetune(mixtures, targets, sr, epochs=5)
"""
from .audio import load, save, load_audio, save_audio
from .models import list_models, load_model, register_model
from .pipeline import Result, Separator, clean, debleed, postprocess_audio
from .metrics import si_sdr, sdr, sir, sar, sir_sar, sir_b, bss_eval, evaluate
from .hub import list_pretrained, download
from .data import simulate_bleed, load_pairs
from .postfilter import cleanbleed_postfilter

__version__ = "0.5.1"


def from_pretrained(name_or_path="girnet", **options):
    """Load a pretrained model ("girnet", "girnet-2ch", "girnet-3ch", "ldwt", "cae")
    or a saved fine-tuned ``.pt`` file in one line. Needs PyTorch."""
    from .pretrained import from_pretrained as _load
    return _load(name_or_path, **options)


def finetune(model, mixtures, targets, sample_rate=None, **options):
    """Fine-tune a model (name, path or loaded model) on paired recordings; returns the model."""
    if isinstance(model, str):
        model = from_pretrained(model)
    model.finetune(mixtures, targets, sample_rate, **options)
    return model


__all__ = ["load", "save", "debleed", "Separator", "clean", "postprocess_audio", "Result", "list_models",
           "load_model", "register_model", "load_audio", "save_audio", "si_sdr", "sdr", "sir", "sar",
           "sir_sar", "sir_b", "bss_eval", "evaluate", "from_pretrained", "finetune", "list_pretrained", "download",
           "simulate_bleed", "load_pairs", "cleanbleed_postfilter"]
