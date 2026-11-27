"""
Formant-preserving loss for anti-buzziness training.

Formants are the resonant peaks in the spectrum that define vowel quality.
Buzziness often comes from formant smearing. This loss explicitly penalizes
differences in formant frequencies between predicted and target audio.

Uses a soft, differentiable approach (softmax-weighted) rather than hard argmax.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F


def spectral_envelope(signal: torch.Tensor, n_fft: int = 2048, hop: int = 240) -> torch.Tensor:
    """Compute the spectral envelope using cepstral liftering.

    Parameters
    ----------
    signal : torch.Tensor
        Audio waveform, shape [B, T].
    n_fft : int
        FFT size.
    hop : int
        Hop size.

    Returns
    -------
    torch.Tensor
        Spectral envelope, shape [B, n_fft//2+1, T'].
    """
    window = torch.hann_window(n_fft, device=signal.device, dtype=signal.dtype)
    spec = torch.stft(signal, n_fft=n_fft, hop_length=hop, window=window, return_complex=True, center=True)
    power = spec.abs().pow(2)
    # Smooth to get envelope
    power_t = power.permute(0, 2, 1)  # [B, T', freq_bins]
    envelope_t = F.avg_pool1d(power_t, kernel_size=15, stride=1, padding=7)
    envelope = envelope_t.permute(0, 2, 1)  # [B, freq_bins, T']
    return envelope


def soft_formant_frequencies(signal: torch.Tensor, sample_rate: int = 48000, hop: int = 240, n_formants: int = 4) -> torch.Tensor:
    """Extract dominant formant frequencies using soft (differentiable) weighting.

    Uses softmax over the spectral envelope to compute a weighted average frequency,
    then iteratively finds the next formant by suppressing the current one.

    Parameters
    ----------
    signal : torch.Tensor
        Audio waveform, shape [B, T].
    sample_rate : int
        Sample rate.
    hop : int
        Hop size.
    n_formants : int
        Number of formants to extract.

    Returns
    -------
    torch.Tensor
        Formant frequencies, shape [B, n_formants, T'].
    """
    n_fft = 2048
    envelope = spectral_envelope(signal, n_fft, hop)  # [B, freq_bins, T']
    freqs = torch.fft.rfftfreq(n_fft, 1.0 / sample_rate).to(signal.device)  # [freq_bins]

    peaks = []
    for _ in range(n_formants):
        # Softmax weighting over frequency bins
        weights = F.softmax(envelope, dim=1)  # [B, freq_bins, T']
        # Weighted average frequency per frame
        peak_freq = (weights * freqs.view(1, -1, 1)).sum(dim=1)  # [B, T']
        peaks.append(peak_freq)
        # Suppress this region for next iteration (soft suppression)
        envelope = envelope * (1.0 - weights)

    return torch.stack(peaks, dim=1)  # [B, n_formants, T']


class FormantLoss(torch.nn.Module):
    """Loss that penalizes formant frequency differences."""

    def __init__(self, sample_rate: int = 48000, hop: int = 240, weight: float = 1.0):
        super().__init__()
        self.sample_rate = sample_rate
        self.hop = hop
        self.weight = weight

    def forward(self, predicted: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """Compute formant loss between predicted and target audio.

        Parameters
        ----------
        predicted : torch.Tensor
            Predicted audio, shape [B, T].
        target : torch.Tensor
            Target audio, shape [B, T].

        Returns
        -------
        torch.Tensor
            Scalar loss value.
        """
        pred_formants = soft_formant_frequencies(predicted, self.sample_rate, self.hop)
        target_formants = soft_formant_frequencies(target, self.sample_rate, self.hop)

        # Penalize frequency differences
        loss = F.l1_loss(pred_formants, target_formants)
        return loss * self.weight
