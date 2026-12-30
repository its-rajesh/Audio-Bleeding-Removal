"""PyTorch architectures of the released CleanBleed models (requires torch)."""
from .girnet import GIRNetSeparator, ModelConfig as GIRNetConfig
from .ldwt import LDWTSeparator, LDWTConfig
from .cae import CAESeparator, CAEConfig
from .cganir import CGANIRSeparator, CGANIRConfig

__all__ = ["GIRNetSeparator", "GIRNetConfig", "LDWTSeparator", "LDWTConfig", "CAESeparator", "CAEConfig",
           "CGANIRSeparator", "CGANIRConfig"]
