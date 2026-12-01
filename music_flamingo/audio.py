"""Carga de audio y extracción de log-mel (réplica del WhisperFeatureExtractor de 128 bandas).

Pipeline de Music Flamingo:
  audio (16 kHz mono) -> ventanas de 30 s (máx. 40 ventanas = 20 min)
  -> log-mel 128 x 3000 por ventana (n_fft=400, hop=160) + máscara de frames válidos.
"""

from __future__ import annotations

import shutil
import subprocess
from functools import lru_cache

import numpy as np
import torch

N_FFT = 400
HOP_LENGTH = 160


# ---------------------------------------------------------------- carga
def load_audio(path: str, sampling_rate: int = 16000) -> np.ndarray:
    """Lee cualquier formato (wav/mp3/flac/...) y devuelve float32 mono a ``sampling_rate``.

    Usa ffmpeg si está disponible; si no, ``soundfile`` + remuestreo lineal.
    """
    if shutil.which("ffmpeg"):
        cmd = ["ffmpeg", "-nostdin", "-v", "error", "-i", path, "-f", "f32le", "-ac", "1", "-ar", str(sampling_rate), "-"]
        out = subprocess.run(cmd, capture_output=True, check=True).stdout
        return np.frombuffer(out, dtype=np.float32).copy()
    import soundfile as sf  # dependencia opcional

    wav, sr = sf.read(path, dtype="float32", always_2d=True)
    wav = wav.mean(axis=1)
    return resample(wav, sr, sampling_rate)


def resample(wav: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    if orig_sr == target_sr:
        return wav.astype(np.float32)
    try:
        from math import gcd

        from scipy.signal import resample_poly

        g = gcd(orig_sr, target_sr)
        return resample_poly(wav, target_sr // g, orig_sr // g).astype(np.float32)
    except ImportError:
        n = int(round(len(wav) * target_sr / orig_sr))
        x_old = np.linspace(0, 1, len(wav), endpoint=False)
        x_new = np.linspace(0, 1, n, endpoint=False)
        return np.interp(x_new, x_old, wav).astype(np.float32)


# ---------------------------------------------------------------- mel
def _hz_to_mel_slaney(f):
    f = np.asarray(f, dtype=np.float64)
    min_log_hz, min_log_mel, logstep = 1000.0, 15.0, 27.0 / np.log(6.4)
    mel = 3.0 * f / 200.0
    return np.where(f >= min_log_hz, min_log_mel + np.log(np.maximum(f, 1e-10) / min_log_hz) * logstep, mel)


def _mel_to_hz_slaney(m):
    m = np.asarray(m, dtype=np.float64)
    min_log_hz, min_log_mel, logstep = 1000.0, 15.0, np.log(6.4) / 27.0
    f = 200.0 * m / 3.0
    return np.where(m >= min_log_mel, min_log_hz * np.exp(logstep * (m - min_log_mel)), f)


@lru_cache(maxsize=4)
def mel_filter_bank(n_mels: int = 128, sampling_rate: int = 16000, n_fft: int = N_FFT) -> np.ndarray:
    """Banco de filtros mel triangulares (escala y normalización "slaney", como librosa/Whisper).

    Devuelve (n_freqs, n_mels).
    """
    n_freqs = 1 + n_fft // 2
    fft_freqs = np.linspace(0, sampling_rate // 2, n_freqs)
    mel_pts = np.linspace(_hz_to_mel_slaney(0.0), _hz_to_mel_slaney(8000.0), n_mels + 2)
    filter_freqs = _mel_to_hz_slaney(mel_pts)
    fdiff = np.diff(filter_freqs)
    slopes = filter_freqs[None, :] - fft_freqs[:, None]
    down = -slopes[:, :-2] / fdiff[:-1]
    up = slopes[:, 2:] / fdiff[1:]
    fb = np.maximum(0.0, np.minimum(down, up))
    enorm = 2.0 / (filter_freqs[2 : n_mels + 2] - filter_freqs[:n_mels])
    return (fb * enorm[None, :]).astype(np.float32)


def log_mel_spectrogram(waveforms: torch.Tensor, n_mels: int = 128, sampling_rate: int = 16000) -> torch.Tensor:
    """waveforms (B, n_samples) -> log-mel normalizado (B, n_mels, n_samples // hop)."""
    window = torch.hann_window(N_FFT, device=waveforms.device)
    stft = torch.stft(waveforms, N_FFT, HOP_LENGTH, window=window, return_complex=True)
    magnitudes = stft[..., :-1].abs() ** 2
    filters = torch.from_numpy(mel_filter_bank(n_mels, sampling_rate)).to(waveforms.device)
    mel = filters.T @ magnitudes
    log_spec = torch.clamp(mel, min=1e-10).log10()
    max_val = log_spec.amax(dim=(1, 2), keepdim=True)
    log_spec = torch.maximum(log_spec, max_val - 8.0)
    return (log_spec + 4.0) / 4.0


def split_into_windows(wav: np.ndarray, sampling_rate: int, chunk_length_s: int, max_audio_len_s: int) -> list[np.ndarray]:
    """Trocea el audio en ventanas consecutivas de ``chunk_length_s`` (la última puede ser parcial)."""
    window = sampling_rate * chunk_length_s
    max_windows = max_audio_len_s // chunk_length_s
    n_win = max(1, (len(wav) + window - 1) // window)
    n_win = min(n_win, max_windows)
    cap = min(len(wav), n_win * window)
    return [wav[i * window : min((i + 1) * window, cap)] for i in range(n_win)]


def extract_features(
    windows: list[np.ndarray], n_mels: int = 128, sampling_rate: int = 16000, chunk_length_s: int = 30
) -> tuple[torch.Tensor, torch.Tensor]:
    """Lista de ventanas -> (input_features (W, n_mels, 3000), input_features_mask (W, 3000))."""
    n_samples = sampling_rate * chunk_length_s
    n_frames = n_samples // HOP_LENGTH
    batch = np.zeros((len(windows), n_samples), dtype=np.float32)
    mask = torch.zeros(len(windows), n_frames, dtype=torch.long)
    for i, w in enumerate(windows):
        w = w[:n_samples]
        batch[i, : len(w)] = w
        mask[i, : min(n_frames, -(-len(w) // HOP_LENGTH))] = 1  # ceil(len / hop)
    feats = log_mel_spectrogram(torch.from_numpy(batch), n_mels, sampling_rate)
    return feats, mask
