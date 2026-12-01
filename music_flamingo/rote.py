"""Rotary Time Embeddings (RoTE) de Music Flamingo.

Idea del paper (Goel et al., 2024 / Music Flamingo §3.2): en lugar de rotar con el índice del token
(θ = -i·2π), se rota con su *timestamp absoluto* en segundos (θ = -τ_i·2π). Así el LLM recibe
representaciones de audio "ancladas en el tiempo", clave para cambios de acorde, tempo o tonalidad.

Esta implementación replica la variante del checkpoint publicado: RoTE axial 2D sobre
(índice de ventana de 30 s, índice temporal dentro de la ventana), ambas moduladas por el
timestamp absoluto, aplicada a las primeras 2·(0.2·1280)=512 dimensiones de la salida del encoder.
"""

from __future__ import annotations

from math import pi

import torch
from torch import nn

from .config import RoTEConfig


def rotate_half_interleaved(x: torch.Tensor) -> torch.Tensor:
    x = x.reshape(*x.shape[:-1], -1, 2)
    x1, x2 = x.unbind(dim=-1)
    return torch.stack((-x2, x1), dim=-1).flatten(-2)


def apply_rotary_time_emb(hidden: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    orig = hidden.dtype
    work = torch.float32 if hidden.device.type == "mps" else torch.float64
    hidden = hidden.to(work)
    cos, sin = cos.to(hidden), sin.to(hidden)
    rot_dim = cos.shape[-1]
    rotated, passthrough = hidden[..., :rot_dim], hidden[..., rot_dim:]
    rotated = rotated * cos + rotate_half_interleaved(rotated) * sin
    return torch.cat((rotated, passthrough), dim=-1).to(orig)


class RotaryTimeEmbedding(nn.Module):
    def __init__(self, cfg: RoTEConfig, audio_hidden_size: int):
        super().__init__()
        self.cfg = cfg
        self.max_pos = cfg.rope_theta  # el checkpoint usa max_position_embeddings == rope_theta
        dim = int(audio_hidden_size * cfg.partial_rotary_factor)
        inv_freq = 1.0 / (cfg.rope_theta ** (torch.arange(0, dim, 2, dtype=torch.float) / dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        positions = torch.arange(int(self.max_pos), dtype=torch.float) / self.max_pos * (2 * pi)
        angles = torch.repeat_interleave(positions[:, None] * inv_freq, 2, dim=-1)
        self.register_buffer("position_angles", angles, persistent=False)

    @property
    def token_step(self) -> float:
        """Segundos por token de audio: 10 ms x4 (conv2 stride 2 + avg-pool 2) = 40 ms."""
        return self.cfg.audio_frame_step * 4

    def window_timestamps(self, window_indices: torch.Tensor, seq_len: int) -> torch.Tensor:
        """Timestamp absoluto (s) de cada token: inicio_ventana + offset dentro de la ventana."""
        offsets = torch.arange(seq_len, device=window_indices.device, dtype=torch.float32) * self.token_step
        return window_indices.float()[:, None] * seq_len * self.token_step + offsets

    @torch.no_grad()
    def forward(self, timestamps: torch.Tensor, seq_len: int) -> tuple[torch.Tensor, torch.Tensor]:
        inv_freq = self.inv_freq
        window_starts = timestamps[:, 0].to(inv_freq)
        window_duration = self.token_step * seq_len
        window_pos = torch.round(window_starts / window_duration) / self.max_pos
        window_freqs = torch.repeat_interleave(window_pos[:, None] * inv_freq, 2, dim=-1)[:, None, :]
        time_freqs = self.position_angles[:seq_len][None, :, :]
        window_freqs, time_freqs = torch.broadcast_tensors(window_freqs, time_freqs)
        freqs = torch.cat((window_freqs, time_freqs), dim=-1)
        freqs = freqs * (-timestamps * 2 * pi).to(freqs).unsqueeze(-1)
        return freqs.cos(), freqs.sin()
