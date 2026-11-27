from __future__ import annotations

import torch
import torch.nn.functional as F

BANDS = ((0.0, 2000.0), (2000.0, 4000.0), (4000.0, 8000.0), (8000.0, 16000.0))
N_FFT = 2048
FLOOR_DB = 60.0


def harmonic_contrast(signal: torch.Tensor, hz: torch.Tensor, voiced: torch.Tensor, hop: int, sample_rate: int = 48000) -> torch.Tensor:
    # Peaks and valleys sit at multiples of the given F0, so one F0 track measures both a recording and its render.
    window = torch.hann_window(N_FFT, device=signal.device)
    power = torch.stft(signal, N_FFT, hop, window=window, return_complex=True).abs().pow(2)
    frames = power.shape[1]
    hz = torch.cat([hz[:1], (hz[:-1] + hz[1:]) / 2, hz[-1:]])[:frames].to(signal.dtype)
    voiced = torch.cat([voiced[:1], voiced[:-1] & voiced[1:], voiced[-1:]])[:frames]
    floor = power.detach().amax() * 10.0 ** (-FLOOR_DB / 10.0) + 1e-20

    bin_hz = sample_rate / N_FFT
    count = int(BANDS[-1][1] / float(hz[voiced].min().clamp(min=1.0))) + 1 if voiced.any() else 1
    harmonics = torch.arange(1, count + 1, device=signal.device, dtype=signal.dtype)
    peak_bins = torch.round(hz.unsqueeze(1) * harmonics / bin_hz).long().clamp(1, N_FFT // 2 - 2)
    valley_bins = torch.round(hz.unsqueeze(1) * (harmonics + 0.5) / bin_hz).long().clamp(1, N_FFT // 2 - 2)
    rows = torch.arange(frames, device=signal.device).unsqueeze(1)
    spectrum = power.t()
    peaks = torch.stack([spectrum[rows, peak_bins + offset] for offset in (-1, 0, 1)]).amax(dim=0)
    valleys = spectrum[rows, valley_bins]
    frequency = hz.unsqueeze(1) * harmonics

    contrasts = []
    for low, high in BANDS:
        inside = ((frequency >= low) & (frequency < high) & voiced.unsqueeze(1)).to(signal.dtype)
        usable = inside.sum(dim=1) >= 2
        if not usable.any():
            contrasts.append(signal.new_full((), float("nan")))
            continue
        ratio = 10.0 * torch.log10(((peaks + floor) * inside).sum(dim=1)[usable] / ((valleys + floor) * inside).sum(dim=1)[usable])
        contrasts.append(ratio.mean())
    return torch.stack(contrasts)


def contrast_error(predicted: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    difference = predicted - target
    return difference[~torch.isnan(difference)].abs().mean() if (~torch.isnan(difference)).any() else predicted.new_zeros(())


MODULATION_BANDS = ((2000.0, 4000.0), (4000.0, 8000.0), (8000.0, 14000.0))
MODULATION_WINDOW = 4096
MODULATION_STRIDE = 4


def envelope_modulation(signal: torch.Tensor, hz: torch.Tensor, voiced: torch.Tensor, hop: int, sample_rate: int = 48000) -> torch.Tensor:
    size = len(signal)
    spectrum = torch.fft.rfft(signal)
    frequencies = torch.fft.rfftfreq(size, 1.0 / sample_rate).to(signal.device)
    window = torch.hann_window(MODULATION_WINDOW, device=signal.device, dtype=signal.dtype)
    bins = torch.fft.rfftfreq(MODULATION_WINDOW, 1.0 / sample_rate).to(signal.device)
    centres = ((torch.arange(len(hz), device=signal.device) + 0.5) * hop).long()
    half = MODULATION_WINDOW // 2
    keep = voiced & (centres >= half) & (centres + half <= size) & (torch.arange(len(hz), device=signal.device) % MODULATION_STRIDE == 0)
    if not keep.any():
        return signal.new_full((len(MODULATION_BANDS),), float("nan"))
    index = centres[keep].unsqueeze(1) + torch.arange(-half, half, device=signal.device)
    tolerance = torch.clamp(0.03 * hz[keep], min=sample_rate / MODULATION_WINDOW).unsqueeze(1)
    near = (bins.unsqueeze(0) - hz[keep].unsqueeze(1)).abs() <= tolerance
    depths = []
    for low, high in MODULATION_BANDS:
        band = ((frequencies >= low) & (frequencies < high)).to(spectrum.real.dtype) * spectrum
        envelope = torch.fft.ifft(F.pad(2.0 * band, (0, size - len(band)))).abs()
        segments = envelope[index]
        mean = segments.mean(dim=1)
        peak = ((torch.fft.rfft((segments - mean.unsqueeze(1)) * window).abs()) * near).amax(dim=1)
        depths.append((2.0 * peak / (mean * window.sum()).clamp_min(1e-12)).mean())
    return torch.stack(depths)
