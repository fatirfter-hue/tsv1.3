from __future__ import annotations

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F


def mel_filterbank(sample_rate: int, n_fft: int, mels: int, low: float, high: float) -> np.ndarray:
    def to_mel(hz):
        return 2595.0 * np.log10(1.0 + np.asarray(hz) / 700.0)

    def to_hz(mel):
        return 700.0 * (10.0 ** (np.asarray(mel) / 2595.0) - 1.0)

    edges = to_hz(np.linspace(to_mel(low), to_mel(high), mels + 2))
    bins = np.linspace(0, sample_rate / 2, n_fft // 2 + 1)
    lower, centre, upper = edges[:-2, None], edges[1:-1, None], edges[2:, None]
    weights = np.maximum(0.0, np.minimum((bins - lower) / (centre - lower), (upper - bins) / (upper - centre)))
    return (weights * (2.0 / (upper - lower))).astype(np.float32)


class SmallDiscriminator(nn.Module):
    """Small CNN discriminator for audio quality assessment.

    A lightweight discriminator that classifies audio as real or generated.
    Used as part of the combined loss to push the model toward producing
    natural-sounding audio.
    """

    def __init__(self):
        super().__init__()
        self.convs = nn.Sequential(
            nn.Conv1d(1, 16, kernel_size=7, stride=2, padding=3),
            nn.LeakyReLU(0.2),
            nn.Conv1d(16, 32, kernel_size=7, stride=2, padding=3),
            nn.LeakyReLU(0.2),
            nn.Conv1d(32, 64, kernel_size=7, stride=2, padding=3),
            nn.LeakyReLU(0.2),
            nn.Conv1d(64, 128, kernel_size=7, stride=2, padding=3),
            nn.LeakyReLU(0.2),
        )
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Linear(128, 1)

    def forward(self, audio: torch.Tensor) -> torch.Tensor:
        # audio: [B, T] or [T]
        if audio.dim() == 1:
            audio = audio.unsqueeze(0)
        x = audio.unsqueeze(1)  # [B, 1, T]
        x = self.convs(x)
        x = self.pool(x).squeeze(-1)
        return self.fc(x).squeeze(-1)


class SSIMLoss(nn.Module):
    """Structural Similarity Index loss for mel spectrograms.

    Measures local structural similarity between predicted and target mels.
    Preserves harmonic structure better than simple L1/L2.
    """

    def __init__(self, window_size: int = 11, sigma: float = 1.5):
        super().__init__()
        self.window_size = window_size
        # Gaussian window
        coords = torch.arange(window_size, dtype=torch.float32) - window_size // 2
        g = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
        g = g / g.sum()
        self.register_buffer("window", g.view(1, 1, -1))

    def forward(self, predicted: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        # predicted, target: [T, bins] or [B, T, bins]
        if predicted.dim() == 2:
            predicted = predicted.unsqueeze(0)
            target = target.unsqueeze(0)

        # [B, T, bins] -> [B, 1, T, bins] for conv2d? Use 1D along time
        # Actually, treat as [B, bins, T] for channel-wise SSIM
        predicted = predicted.permute(0, 2, 1)  # [B, bins, T]
        target = target.permute(0, 2, 1)

        # Compute SSIM along time dimension
        # SSIM computed per-channel with groups=1 by expanding window to match channels
        w = self.window.expand(predicted.shape[1], -1, -1)
        mu_pred = F.conv1d(predicted, w, padding=self.window_size // 2, groups=predicted.shape[1])
        mu_target = F.conv1d(target, w, padding=self.window_size // 2, groups=target.shape[1])

        mu_pred_sq = mu_pred ** 2
        mu_target_sq = mu_target ** 2
        mu_pred_target = mu_pred * mu_target

        sigma_pred_sq = F.conv1d(predicted ** 2, w, padding=self.window_size // 2, groups=predicted.shape[1]) - mu_pred_sq
        sigma_target_sq = F.conv1d(target ** 2, w, padding=self.window_size // 2, groups=target.shape[1]) - mu_target_sq
        sigma_pred_target = F.conv1d(predicted * target, w, padding=self.window_size // 2, groups=predicted.shape[1]) - mu_pred_target

        C1 = 0.01 ** 2
        C2 = 0.03 ** 2

        ssim = ((2 * mu_pred_target + C1) * (2 * sigma_pred_target + C2)) / \
               ((mu_pred_sq + mu_target_sq + C1) * (sigma_pred_sq + sigma_target_sq + C2))

        return 1.0 - ssim.mean()


class SpectralLoss(nn.Module):
    """Combined audio loss: MS-STFT + L1 waveform + SSIM on mel + discriminator.

    This replaces the previous spectral-only loss with a comprehensive
    loss function that targets multiple aspects of audio quality.

    Components:
    1. Multi-scale STFT (MS-STFT): L1 on magnitude + phase across multiple FFT sizes
    2. L1 waveform loss: direct L1 on the waveform
    3. SSIM on mel spectrogram: preserves local harmonic structure
    4. Discriminator: pushes toward natural-sounding audio
    """

    def __init__(self, sample_rate: int = 48000, mels: int = 128, mel_weight: float = 1.0, floor_db: float = 50.0):
        super().__init__()
        self.sample_rate = sample_rate
        self.floor = 10.0 ** (-floor_db / 20.0)
        # MS-STFT windows
        for n_fft in (256, 512, 1024):
            self.register_buffer(f"window{n_fft}", torch.hann_window(n_fft))
        # SSIM on mel
        self.ssim = SSIMLoss()
        # Small discriminator
        self.discriminator = SmallDiscriminator()

    def forward(self, predicted: torch.Tensor, target: torch.Tensor, weights: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
        # 1. MS-STFT loss: magnitude + phase across multiple FFT sizes
        ms_stft_loss = torch.tensor(0.0, device=predicted.device, dtype=predicted.dtype)
        for n_fft in (256, 512, 1024):
            hop = n_fft // 4
            window = getattr(self, f"window{n_fft}")
            pred_complex = torch.stft(predicted, n_fft, hop, window=window, return_complex=True, center=True, pad_mode="constant")
            target_complex = torch.stft(target, n_fft, hop, window=window, return_complex=True, center=True, pad_mode="constant")
            # Magnitude L1 (normalized by target mean)
            mag_loss = (pred_complex.abs() - target_complex.abs()).abs().mean() / (target_complex.abs().mean() + 1e-5)
            # Phase-aware complex L1 (normalized)
            phase_loss = (pred_complex - target_complex).abs().mean() / (target_complex.abs().mean() + 1e-5)
            ms_stft_loss = ms_stft_loss + mag_loss + phase_loss
        ms_stft_loss = ms_stft_loss / 3.0

        # 2. L1 waveform loss
        waveform_l1 = (predicted - target).abs().mean()

        # 3. SSIM on mel spectrogram
        # Compute mel spectrograms
        pred_mel = self._mel_spectrogram(predicted)
        target_mel = self._mel_spectrogram(target)
        ssim_loss = self.ssim(pred_mel, target_mel)

        # 4. Discriminator loss (generator wants discriminator to say "real")
        disc_out = self.discriminator(predicted)
        disc_loss = torch.nn.functional.binary_cross_entropy_with_logits(
            disc_out, torch.ones_like(disc_out)
        )

        # Variance penalty: penalize when predicted is smoother than target
        # Prevents muffled/metallic sound from over-smoothing
        pred_var = predicted.var()
        target_var = target.var()
        variance_penalty = torch.relu(target_var - pred_var) / target_var.clamp_min(1e-5)

        # Combine all losses
        total = ms_stft_loss + 0.5 * waveform_l1 + 0.5 * ssim_loss + 0.1 * disc_loss + 0.1 * variance_penalty

        return {
            "total": total,
            "ms_stft": ms_stft_loss,
            "waveform_l1": waveform_l1,
            "ssim": ssim_loss,
            "disc": disc_loss,
            "variance_penalty": variance_penalty,
        }

    def _mel_spectrogram(self, audio: torch.Tensor) -> torch.Tensor:
        """Compute mel spectrogram from audio."""
        n_fft = 1024
        hop = 256
        window = torch.hann_window(n_fft, device=audio.device, dtype=audio.dtype)
        spec = torch.stft(audio, n_fft=n_fft, hop_length=hop, window=window, return_complex=True, center=True)
        mag = spec.abs()
        # Simple mel filterbank (triangular)
        mel_fb = torch.from_numpy(mel_filterbank(48000, n_fft, 80, 40.0, 16000.0)).to(audio.device, dtype=audio.dtype)
        mel = torch.matmul(mel_fb, mag)
        mel = torch.log(torch.clamp(mel, min=1e-5))
        return mel.T  # [T, 80]