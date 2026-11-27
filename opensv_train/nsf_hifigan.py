"""
STFT module for mel spectrogram extraction.

Ported and simplified from DiffSinger's modules/nsf_hifigan/nvSTFT.py.
"""
from __future__ import annotations

import librosa
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F


class STFT(nn.Module):
    """Short-Time Fourier Transform for mel spectrogram extraction."""

    def __init__(
            self, sampling_rate: int, num_mel_bins: int = 128, n_fft: int = 1024,
            win_size: int = 1024, hop_size: int = 256, fmin: float = 40, fmax: float = 16000,
            device: str = 'cpu'
    ):
        super().__init__()
        self.sampling_rate = sampling_rate
        self.num_mel_bins = num_mel_bins
        self.n_fft = n_fft
        self.win_size = win_size
        self.hop_size = hop_size
        self.fmin = fmin
        self.fmax = fmax
        self.device = device

        # Create mel filterbank
        mel_filter = librosa.filters.mel(
            sr=sampling_rate, n_fft=n_fft, n_mels=num_mel_bins, fmin=fmin, fmax=fmax
        )
        self.register_buffer('mel_filter', torch.from_numpy(mel_filter).float())

        # Create window
        window = torch.hann_window(win_size)
        self.register_buffer('window', window)

    def get_mel(self, audio: torch.Tensor, keyshift: float = 0, speed: float = 1) -> torch.Tensor:
        """Compute mel spectrogram from audio.

        Parameters
        ----------
        audio : torch.Tensor
            Audio waveform, shape [B, T].
        keyshift : float
            Pitch shift in semitones.
        speed : float
            Speed factor.

        Returns
        -------
        torch.Tensor
            Mel spectrogram, shape [B, T', num_mel_bins].
        """
        # Adjust hop size for speed
        hop = int(self.hop_size / speed)

        # Compute STFT
        spec = torch.stft(
            audio,
            n_fft=self.n_fft,
            hop_length=hop,
            win_length=self.win_size,
            window=self.window.to(audio.device),
            center=True,
            return_complex=True
        )  # [B, n_fft//2+1, T']

        # Apply pitch shift if needed
        if keyshift != 0:
            spec = self._pitch_shift(spec, keyshift)

        # Magnitude
        mag = spec.abs()  # [B, n_fft//2+1, T']

        # Apply mel filterbank
        mel = torch.matmul(self.mel_filter.to(audio.device), mag)  # [B, num_mel_bins, T']

        # Convert to log scale
        mel = torch.log(torch.clamp(mel, min=1e-5))

        return mel

    def _pitch_shift(self, spec: torch.Tensor, keyshift: float) -> torch.Tensor:
        """Apply pitch shift to spectrogram."""
        # Simple frequency shift
        shift_bins = int(round(keyshift * self.n_fft / self.sampling_rate))
        if shift_bins > 0:
            spec = F.pad(spec, (0, 0, shift_bins, 0))[:, shift_bins:, :]
        elif shift_bins < 0:
            spec = F.pad(spec, (0, 0, 0, -shift_bins))[:, :shift_bins, :]
        return spec
