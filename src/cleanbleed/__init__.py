"""CleanBleed: model selection, postprocessing, and reference-based evaluation."""
from .audio import load, save, load_audio, save_audio
from .models import list_models, load_model, register_model
from .pipeline import Result, Separator, clean, debleed, postprocess_audio
from .metrics import si_sdr, sdr, sir, sar, sir_sar, sir_b, evaluate

__version__ = "0.3.0"
__all__ = ["load", "save", "debleed", "Separator", "clean", "postprocess_audio", "Result", "list_models", "load_model",
           "register_model", "load_audio", "save_audio", "si_sdr", "sdr", "sir", "sar", "sir_sar", "sir_b", "evaluate"]
