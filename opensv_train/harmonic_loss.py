"""Differentiable F0-aware harmonic/noise supervision.

The old NumPy separator metric detached the prediction, so its training
weight had no effect. Keep the predicted spectrum inside autograd instead.
"""
from __future__ import annotations

import math
import torch

BANDS = ((80., 2000.), (2000., 4000.), (4000., 8000.), (8000., 16000.))


def _contrast(audio, f0, voiced, samplerate, hop, n_fft):
    if audio.ndim != 1:
        raise ValueError('harmonic loss expects one mono phrase')
    f0 = torch.as_tensor(f0, device=audio.device, dtype=audio.dtype).reshape(-1)
    if f0.numel() != (audio.numel()+hop-1)//hop:
        raise ValueError('F0 must contain one value per audio frame')
    voiced = (f0 > 0) if voiced is None else torch.as_tensor(voiced, device=audio.device, dtype=torch.bool)
    window = torch.hann_window(n_fft, device=audio.device, dtype=audio.dtype)
    power = torch.stft(audio, n_fft, hop, window=window, return_complex=True,
                       pad_mode='constant').abs().square().t()
    count = power.shape[0]
    hz = torch.cat([f0[:1], (f0[:-1]+f0[1:])*.5, f0[-1:]])[:count].clamp_min(1)
    valid = torch.cat([voiced[:1], voiced[:-1] & voiced[1:], voiced[-1:]])[:count]
    frequencies = torch.fft.rfftfreq(n_fft, 1./samplerate).to(audio.device, audio.dtype)
    multiple = frequencies[None, :] / hz[:, None]
    distance = (multiple-multiple.round()).abs()*hz[:, None]
    width = min(1.25*samplerate/n_fft, 60.)
    harmonic = torch.exp(-.5*(distance/width).square())
    floor = power.detach().amax()*1e-6 + torch.finfo(audio.dtype).tiny
    contrasts, masks = [], []
    for low, high in BANDS:
        band = ((frequencies >= low) & (frequencies < min(high, samplerate/2))).to(audio.dtype)
        peak, valley = harmonic*band, (1-harmonic)*band
        peak_power = (power*peak).sum(1)/peak.sum(1).clamp_min(1e-8)
        valley_power = (power*valley).sum(1)/valley.sum(1).clamp_min(1e-8)
        contrasts.append(torch.log(peak_power+floor)-torch.log(valley_power+floor))
        masks.append(valid & ((power*band).sum(1) > floor*band.sum()))
    return torch.stack(contrasts), torch.stack(masks)


def harmonic_noise_ratio(audio, samplerate=48000, algorithm=None, model_path=None,
                         *, f0, voiced=None, hop=240, n_fft=2048):
    """Band/frame log power ratios; F0 is required, not a constant 440 Hz.

    Algorithm/model_path remain accepted for configuration compatibility.
    This training measure needs no detached neural separator.
    """
    return _contrast(audio, f0, voiced, samplerate, hop, n_fft)[0]


class HarmonicNoiseLoss(torch.nn.Module):
    def __init__(self, samplerate=48000, algorithm=None, model_path=None,
                 weight=1., hop=240, n_fft=2048):
        super().__init__()
        self.samplerate = samplerate
        self.hop, self.n_fft = hop, n_fft
        self.weight = weight

    def forward(self, predicted, target, f0, voiced=None):
        prediction, _ = _contrast(predicted, f0, voiced, self.samplerate, self.hop, self.n_fft)
        with torch.no_grad():
            reference, valid = _contrast(target, f0, voiced, self.samplerate, self.hop, self.n_fft)
        if not valid.any():
            return predicted.sum()*0
        # One loss unit is 10 dB of harmonic/interharmonic contrast error.
        return (prediction-reference).abs()[valid].mean() / math.log(10.) * self.weight
