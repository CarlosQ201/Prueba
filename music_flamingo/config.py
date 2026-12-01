"""Configuraciones de la réplica de Music Flamingo.

Los valores por defecto reproducen exactamente el checkpoint público
``nvidia/music-flamingo-2601-hf`` (AF-Whisper 32 capas + RoTE + MLP + Qwen2.5-7B).
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path


@dataclass
class AudioEncoderConfig:
    """AF-Whisper: encoder estilo Whisper-large-v3 (128 mels, 32 capas, 1280 dims)."""

    num_mel_bins: int = 128
    hidden_size: int = 1280
    intermediate_size: int = 5120
    num_attention_heads: int = 20
    num_hidden_layers: int = 32
    max_source_positions: int = 1500  # 3000 frames de mel / 2 (conv2 con stride 2)
    dropout: float = 0.0
    attention_dropout: float = 0.0


@dataclass
class TextConfig:
    """LLM decoder-only tipo Qwen2.5-7B."""

    vocab_size: int = 151672
    hidden_size: int = 3584
    intermediate_size: int = 18944
    num_hidden_layers: int = 28
    num_attention_heads: int = 28
    num_key_value_heads: int = 4
    rms_norm_eps: float = 1e-6
    rope_theta: float = 1_000_000.0
    max_position_embeddings: int = 32768
    tie_word_embeddings: bool = False

    @property
    def head_dim(self) -> int:
        return self.hidden_size // self.num_attention_heads


@dataclass
class RoTEConfig:
    """Rotary Time Embeddings aplicadas a la salida del encoder de audio."""

    enabled: bool = True
    rope_theta: float = 1200.0  # también se usa como max_position_embeddings (como en el checkpoint)
    partial_rotary_factor: float = 0.2  # 0.2 * 1280 = 256 dims por eje (ventana + tiempo) -> 512 rotadas
    audio_frame_step: float = 0.01  # 10 ms por frame de mel (hop 160 @ 16 kHz)


@dataclass
class MusicFlamingoConfig:
    audio_config: AudioEncoderConfig = field(default_factory=AudioEncoderConfig)
    text_config: TextConfig = field(default_factory=TextConfig)
    rote: RoTEConfig = field(default_factory=RoTEConfig)

    # Tokens especiales (ids del tokenizer Qwen2.5 extendido de MF-2601)
    audio_token_id: int = 151667  # <sound>
    audio_bos_token_id: int | None = 151670  # <|sound_bos|>
    audio_eos_token_id: int | None = 151671  # <|sound_eos|>
    eos_token_id: int = 151645  # <|im_end|>
    pad_token_id: int = 151669

    projector_bias: bool = True

    # Procesado de audio
    sampling_rate: int = 16000
    chunk_length_s: int = 30  # ventanas de 30 s
    max_audio_len_s: int = 1200  # 20 min (40 ventanas)

    # ------------------------------------------------------------------ I/O
    def to_dict(self) -> dict:
        return asdict(self)

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2))

    @classmethod
    def from_dict(cls, d: dict) -> "MusicFlamingoConfig":
        d = dict(d)
        return cls(
            audio_config=AudioEncoderConfig(**d.pop("audio_config", {})),
            text_config=TextConfig(**d.pop("text_config", {})),
            rote=RoTEConfig(**d.pop("rote", {})),
            **d,
        )

    @classmethod
    def load(cls, path: str | Path) -> "MusicFlamingoConfig":
        return cls.from_dict(json.loads(Path(path).read_text()))

    @classmethod
    def from_hf_config(cls, hf: dict) -> "MusicFlamingoConfig":
        """Convierte un ``config.json`` de Hugging Face (audioflamingo3 / musicflamingo)."""
        a, t = hf["audio_config"], hf["text_config"]
        audio = AudioEncoderConfig(
            num_mel_bins=a.get("num_mel_bins", 128),
            hidden_size=a["hidden_size"],
            intermediate_size=a["intermediate_size"],
            num_attention_heads=a["num_attention_heads"],
            num_hidden_layers=a["num_hidden_layers"],
            max_source_positions=a.get("max_source_positions", 1500),
        )
        rope_t = t.get("rope_parameters") or {}
        text = TextConfig(
            vocab_size=t["vocab_size"],
            hidden_size=t["hidden_size"],
            intermediate_size=t["intermediate_size"],
            num_hidden_layers=t["num_hidden_layers"],
            num_attention_heads=t["num_attention_heads"],
            num_key_value_heads=t["num_key_value_heads"],
            rms_norm_eps=t.get("rms_norm_eps", 1e-6),
            rope_theta=rope_t.get("rope_theta", t.get("rope_theta", 1e6)),
            max_position_embeddings=t.get("max_position_embeddings", 32768),
            tie_word_embeddings=t.get("tie_word_embeddings", False),
        )
        is_mf2 = hf.get("model_type") == "musicflamingo"
        rp = hf.get("rope_parameters") or {}
        rote = RoTEConfig(
            enabled=is_mf2,
            rope_theta=rp.get("rope_theta", 1200.0),
            partial_rotary_factor=rp.get("partial_rotary_factor", 0.2),
            audio_frame_step=hf.get("audio_frame_step", 0.01),
        )
        return cls(
            audio_config=audio,
            text_config=text,
            rote=rote,
            audio_token_id=hf["audio_token_id"],
            audio_bos_token_id=hf.get("audio_bos_token_id") if is_mf2 else None,
            audio_eos_token_id=hf.get("audio_eos_token_id") if is_mf2 else None,
            eos_token_id=t.get("eos_token_id") if t.get("eos_token_id") is not None else 151645,
            pad_token_id=t.get("pad_token_id") if t.get("pad_token_id") is not None else 0,
            projector_bias=hf.get("projector_bias", True),
            max_audio_len_s=1200 if is_mf2 else 600,
        )


# ---------------------------------------------------------------- presets
def music_flamingo_2601() -> MusicFlamingoConfig:
    """Arquitectura completa (~8.3B parámetros), idéntica a nvidia/music-flamingo-2601-hf."""
    return MusicFlamingoConfig()


def music_flamingo_v1() -> MusicFlamingoConfig:
    """Primera versión (nvidia/music-flamingo-hf): sin RoTE ni tokens bos/eos de audio, 10 min."""
    return MusicFlamingoConfig(
        rote=RoTEConfig(enabled=False),
        audio_token_id=151669,
        audio_bos_token_id=None,
        audio_eos_token_id=None,
        pad_token_id=151671,
        max_audio_len_s=600,
    )


def tiny(vocab_size: int = 512) -> MusicFlamingoConfig:
    """Versión diminuta para pruebas en CPU / experimentos rápidos (~1M parámetros)."""
    return MusicFlamingoConfig(
        audio_config=AudioEncoderConfig(
            hidden_size=128, intermediate_size=256, num_attention_heads=4, num_hidden_layers=2
        ),
        text_config=TextConfig(
            vocab_size=vocab_size,
            hidden_size=128,
            intermediate_size=256,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            max_position_embeddings=8192,
        ),
        audio_token_id=vocab_size - 3,
        audio_bos_token_id=vocab_size - 2,
        audio_eos_token_id=vocab_size - 1,
        eos_token_id=vocab_size - 4,
        pad_token_id=vocab_size - 5,
        max_audio_len_s=120,
    )


PRESETS = {"music-flamingo-2601": music_flamingo_2601, "music-flamingo-v1": music_flamingo_v1, "tiny": tiny}
