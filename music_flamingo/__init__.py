"""Réplica open-source de Music Flamingo (NVIDIA): un LALM que "escucha" y razona sobre música."""

from .config import MusicFlamingoConfig, PRESETS
from .model import MusicFlamingoForConditionalGeneration
from .processor import ByteTokenizer, HFTokenizer, MusicFlamingoProcessor

__all__ = [
    "MusicFlamingoConfig",
    "MusicFlamingoForConditionalGeneration",
    "MusicFlamingoProcessor",
    "HFTokenizer",
    "ByteTokenizer",
    "PRESETS",
]
__version__ = "0.1.0"
