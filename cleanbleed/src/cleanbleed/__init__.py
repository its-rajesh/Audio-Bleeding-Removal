"""Model-agnostic post-processing of aligned close-microphone estimates."""
from .api import clean, estimates_from_masks, PRESETS
__version__ = "0.1.0"
__all__ = ["clean", "estimates_from_masks", "PRESETS"]
