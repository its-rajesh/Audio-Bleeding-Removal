"""CleanBleed: model selection, postprocessing, and reference-based evaluation."""
from .audio import load_audio, save_audio
from .models import list_models, load_model, register_model
from .pipeline import Result, clean, postprocess_audio
from .metrics import si_sdr, sir_sar, sir_b, evaluate

__version__ = "0.1.0"
__all__ = ["clean", "postprocess_audio", "Result", "list_models", "load_model",
           "register_model", "load_audio", "save_audio", "si_sdr", "sir_sar", "sir_b", "evaluate"]
