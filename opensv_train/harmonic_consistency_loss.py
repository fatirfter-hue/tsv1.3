"""
Harmonic consistency loss for anti-buzziness training.

Computes a differentiable harmonic structure loss using STFT.
Measures the ratio of energy at harmonic frequencies vs. total energy,
and penalizes the model when its output has a different harmonic structure
than the target. This directly targets buzziness at the spectral level.

Unlike the spectral loss (which only measures magnitude similarity),
this loss measures whether the harmonic structure matches.
"""
from __future__ import annotations

import math
import torch
import torch.nn.functional as F


def harmonic_energy_ratio(audio: torch.Tensor, f0: float = 440.0, n_fft: int = 2048, hop: int = 256, sample_rate: int = 48000) -> torch.Tensor:
    """Compute the ratio of harmonic energy to total energy (differentiable).

    Uses STFT to measure energy at harmonic frequencies vs. total energy.
    Higher ratio = more harmonic (cleaner), lower ratio = more noisy (buzzy).

    Parameters
    ----------
    audio : torch.Tensor
        Audio waveform, shape [B, T] or [T].
    f0 : float
        Fundamental frequency for harmonic analysis.
    n_fft : int
        FFT size.
    hop : int
        Hop size.
    sample_rate : int
        Sample rate.

    Returns
    -------
    torch.Tensor
        Scalar ratio.
    """
    if audio.dim() == 1:
        audio = audio.unsqueeze(0)

    window = torch.hann_window(n_fft, device=audio.device, dtype=audio.dtype)
    spec = torch.stft(audio, n_fft=n_fft, hop_length=hop, window=window, return_complex=True, center=True)
    power = spec.abs().pow(2)  # [B, n_fft//2+1, T']

    freqs = torch.fft.rfftfreq(n_fft, 1.0 / sample_rate).to(audio.device)

    # Find harmonic frequency bins
    harmonics = torch.arange(1, 20, device=audio.device, dtype=audio.dtype) * f0
    harmonic_bins = (harmonics / (sample_rate / n_fft)).long().clamp(1, n_fft // 2 - 1)

    # Energy at harmonic bins
    harmonic_mask = torch.zeros(n_fft // 2 + 1, device=audio.device, dtype=audio.dtype)
    for hb in harmonic_bins:
        # Include a small band around each harmonic
        harmonic_mask[max(0, hb - 2):min(n_fft // 2 + 1, hb + 3)] = 1.0

    harmonic_energy = (power * harmonic_mask.view(1, -1, 1)).sum()
    total_energy = power.sum() + 1e-10

    return harmonic_energy / total_energy


class HarmonicConsistencyLoss(torch.nn.Module):
    """Loss that penalizes harmonic structure mismatch.

    Measures the difference in harmonic energy ratio between predicted
    and target audio. This directly targets buzziness by ensuring the
    model produces the right amount of harmonic vs. noise energy.
    """

    def __init__(self, sample_rate: int = 48000, weight: float = 1.0):
        super().__init__()
        self.sample_rate = sample_rate
        self.weight = weight

    def forward(self, predicted: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """Compute harmonic consistency loss."""
        # Use multiple F0 estimates (common singing pitches)
        f0_values = [220.0, 330.0, 440.0, 550.0, 660.0]
        pred_ratios = []
        target_ratios = []
        for f0 in f0_values:
            pred_ratios.append(harmonic_energy_ratio(predicted, f0, sample_rate=self.sample_rate))
            target_ratios.append(harmonic_energy_ratio(target, f0, sample_rate=self.sample_rate))

        pred_ratio = torch.stack(pred_ratios).mean()
        target_ratio = torch.stack(target_ratios).mean()

        loss = (pred_ratio - target_ratio).abs()
        return loss * self.weight