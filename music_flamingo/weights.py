"""Carga de pesos oficiales (safetensors de Hugging Face) en la réplica, y guardado/carga propios."""

from __future__ import annotations

import json
from pathlib import Path

import torch

from .config import MusicFlamingoConfig
from .model import MusicFlamingoForConditionalGeneration


def normalize_key(k: str) -> str:
    """Unifica los distintos esquemas de nombres (checkpoint en disco / transformers v5)."""
    if k.startswith("model."):
        k = k[len("model."):]
    if k.startswith("language_model.model."):
        k = "language_model." + k[len("language_model.model."):]
    if k.startswith("language_model.lm_head."):
        k = "lm_head." + k[len("language_model.lm_head."):]
    return k


def load_state_dict_into(model: torch.nn.Module, state: dict, strict: bool = True) -> None:
    state = {normalize_key(k): v for k, v in state.items()}
    missing, unexpected = model.load_state_dict(state, strict=False)
    missing = [m for m in missing if not m.endswith(("inv_freq", "position_angles"))]
    if model.config.text_config.tie_word_embeddings:
        missing = [m for m in missing if m != "lm_head.weight"]
    if strict and (missing or unexpected):
        raise RuntimeError(f"Claves faltantes: {missing[:10]}... inesperadas: {unexpected[:10]}...")


def download(repo_id: str, tokenizer_only: bool = False) -> str:
    """Descarga un repo del Hub a la caché de ``MF_HOME`` (p. ej. el disco Lexar) y devuelve la carpeta."""
    from huggingface_hub import snapshot_download

    from .paths import hf_cache_dir

    patterns = ["tokenizer*.json"] if tokenizer_only else ["*.json", "*.safetensors", "*.jinja", "*.txt"]
    return snapshot_download(repo_id, allow_patterns=patterns, cache_dir=str(hf_cache_dir()))


def from_pretrained(
    path_or_repo: str, dtype: torch.dtype = torch.bfloat16, device: str | torch.device = "cpu"
) -> MusicFlamingoForConditionalGeneration:
    """Carga ``nvidia/music-flamingo-2601-hf`` (o ``-hf`` v1) desde una carpeta local o del Hub."""
    from safetensors.torch import load_file

    path = Path(path_or_repo)
    if not path.exists():
        path = Path(download(path_or_repo))

    if (path / "music_flamingo_config.json").exists():
        cfg = MusicFlamingoConfig.load(path / "music_flamingo_config.json")
    else:
        cfg = MusicFlamingoConfig.from_hf_config(json.loads((path / "config.json").read_text()))

    with torch.device("meta"):
        model = MusicFlamingoForConditionalGeneration(cfg)
    model = model.to_empty(device=device).to(dtype)
    # los buffers no persistentes (RoPE/RoTE) deben recalcularse en float32
    _reset_buffers(model, device)

    state = {}
    for f in sorted(path.glob("*.safetensors")):
        state.update(load_file(str(f), device=str(device)))
    load_state_dict_into(model, {k: v.to(dtype) for k, v in state.items()})
    return model.eval()


def _reset_buffers(model, device):
    fresh_rote = None
    if model.pos_emb is not None:
        from .rote import RotaryTimeEmbedding

        fresh_rote = RotaryTimeEmbedding(model.config.rote, model.config.audio_config.hidden_size)
        model.pos_emb.inv_freq = fresh_rote.inv_freq.to(device)
        model.pos_emb.position_angles = fresh_rote.position_angles.to(device)
    from .llm import RotaryEmbedding

    t = model.config.text_config
    model.language_model.rotary_emb.inv_freq = RotaryEmbedding(t.head_dim, t.rope_theta).inv_freq.to(device)


def save(model: MusicFlamingoForConditionalGeneration, out_dir: str | Path) -> None:
    from safetensors.torch import save_file

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    model.config.save(out / "music_flamingo_config.json")
    state = {k: v.contiguous() for k, v in model.state_dict().items()}
    if model.config.text_config.tie_word_embeddings:
        state.pop("lm_head.weight", None)
    save_file(state, str(out / "model.safetensors"))
