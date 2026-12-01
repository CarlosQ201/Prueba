"""AF-Whisper: el encoder de audio unificado de Audio Flamingo 3 / Music Flamingo.

Es un encoder Whisper-large-v3 (pre-LayerNorm) seguido de un average-pooling temporal x2 y
una LayerNorm final. Por cada ventana de 30 s:
  mel (128, 3000) -conv1-> (1280, 3000) -conv2 s=2-> (1280, 1500) -32 capas-> -avgpool 2-> (750, 1280)
es decir, un token de audio cada 40 ms.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from .config import AudioEncoderConfig


def feat_extract_output_lengths(input_lengths: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Longitud tras conv2 (stride 2) y tras el avg-pool (stride 2)."""
    after_conv = (input_lengths - 1) // 2 + 1
    after_pool = (after_conv - 2) // 2 + 1
    return after_conv, after_pool


class WhisperAttention(nn.Module):
    def __init__(self, dim: int, heads: int, dropout: float = 0.0):
        super().__init__()
        self.heads, self.head_dim, self.dropout = heads, dim // heads, dropout
        self.q_proj = nn.Linear(dim, dim)
        self.k_proj = nn.Linear(dim, dim, bias=False)
        self.v_proj = nn.Linear(dim, dim)
        self.out_proj = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor, key_mask: torch.Tensor | None) -> torch.Tensor:
        b, t, d = x.shape
        q, k, v = (p(x).view(b, t, self.heads, self.head_dim).transpose(1, 2) for p in (self.q_proj, self.k_proj, self.v_proj))
        attn_mask = key_mask[:, None, None, :] if key_mask is not None else None
        out = F.scaled_dot_product_attention(
            q, k, v, attn_mask=attn_mask, dropout_p=self.dropout if self.training else 0.0
        )
        return self.out_proj(out.transpose(1, 2).reshape(b, t, d))


class WhisperEncoderLayer(nn.Module):
    def __init__(self, cfg: AudioEncoderConfig):
        super().__init__()
        d = cfg.hidden_size
        self.self_attn = WhisperAttention(d, cfg.num_attention_heads, cfg.attention_dropout)
        self.self_attn_layer_norm = nn.LayerNorm(d)
        self.fc1 = nn.Linear(d, cfg.intermediate_size)
        self.fc2 = nn.Linear(cfg.intermediate_size, d)
        self.final_layer_norm = nn.LayerNorm(d)
        self.dropout = cfg.dropout

    def forward(self, x: torch.Tensor, key_mask: torch.Tensor | None) -> torch.Tensor:
        h = self.self_attn(self.self_attn_layer_norm(x), key_mask)
        x = x + F.dropout(h, self.dropout, self.training)
        h = self.fc2(F.gelu(self.fc1(self.final_layer_norm(x))))
        return x + F.dropout(h, self.dropout, self.training)


class AFWhisperEncoder(nn.Module):
    def __init__(self, cfg: AudioEncoderConfig):
        super().__init__()
        self.cfg = cfg
        d = cfg.hidden_size
        self.conv1 = nn.Conv1d(cfg.num_mel_bins, d, kernel_size=3, padding=1)
        self.conv2 = nn.Conv1d(d, d, kernel_size=3, stride=2, padding=1)
        self.embed_positions = nn.Embedding(cfg.max_source_positions, d)
        self.embed_positions.requires_grad_(False)
        self.layers = nn.ModuleList(WhisperEncoderLayer(cfg) for _ in range(cfg.num_hidden_layers))
        self.avg_pooler = nn.AvgPool1d(2, stride=2)
        self.layer_norm = nn.LayerNorm(d)
        self.gradient_checkpointing = False

    def forward(self, input_features: torch.Tensor, input_features_mask: torch.Tensor | None = None) -> torch.Tensor:
        """input_features (W, n_mels, T) -> (W, T // 4, hidden)."""
        seq_len = (input_features.shape[-1] - 1) // 2 + 1
        key_mask = None
        if input_features_mask is not None:
            lengths = (input_features_mask.sum(-1) - 1) // 2 + 1
            key_mask = torch.arange(seq_len, device=input_features.device)[None, :] < lengths[:, None]

        x = F.gelu(self.conv1(input_features))
        x = F.gelu(self.conv2(x)).permute(0, 2, 1)
        x = x + self.embed_positions.weight[:seq_len]
        x = F.dropout(x, self.cfg.dropout, self.training)
        for layer in self.layers:
            if self.gradient_checkpointing and self.training:
                x = torch.utils.checkpoint.checkpoint(layer, x, key_mask, use_reentrant=False)
            else:
                x = layer(x, key_mask)
        x = self.avg_pooler(x.permute(0, 2, 1)).permute(0, 2, 1)
        return self.layer_norm(x)


class AudioProjector(nn.Module):
    """Adaptador MLP (Linear-GELU-Linear) que lleva los embeddings de audio al espacio del LLM."""

    def __init__(self, audio_dim: int, text_dim: int, bias: bool = True):
        super().__init__()
        self.linear_1 = nn.Linear(audio_dim, text_dim, bias=bias)
        self.linear_2 = nn.Linear(text_dim, text_dim, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear_2(F.gelu(self.linear_1(x)))
