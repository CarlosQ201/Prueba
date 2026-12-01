"""Rutas del proyecto: permite que todo (pesos, caché de Hugging Face, checkpoints) viva en una
unidad externa (p. ej. un SSD Lexar) definiendo ``MF_HOME``.

    export MF_HOME=/Volumes/Lexar/music-flamingo      # macOS
    export MF_HOME=/media/$USER/Lexar/music-flamingo  # Linux
    $env:MF_HOME = "E:\\music-flamingo"                # Windows (PowerShell)

Si ``MF_HOME`` no está definido se usa la carpeta del repositorio.
"""

from __future__ import annotations

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent


def mf_home() -> Path:
    home = Path(os.environ.get("MF_HOME", REPO_ROOT)).expanduser()
    home.mkdir(parents=True, exist_ok=True)
    return home


def hf_cache_dir() -> Path:
    """Caché de descargas del Hub dentro de MF_HOME (salvo que HF_HOME ya esté definido)."""
    if os.environ.get("HF_HOME"):
        return Path(os.environ["HF_HOME"]) / "hub"
    d = mf_home() / "hf_cache" / "hub"
    d.mkdir(parents=True, exist_ok=True)
    return d


def checkpoints_dir() -> Path:
    d = mf_home() / "checkpoints"
    d.mkdir(parents=True, exist_ok=True)
    return d


def default_device() -> str:
    import torch

    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"  # Mac con Apple Silicon
    return "cpu"
