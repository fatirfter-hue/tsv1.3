import numpy as np
import torch

from opensv_train.harmonicity import MODULATION_BANDS, contrast_error, envelope_modulation, harmonic_contrast

SAMPLE_RATE = 48000
HOP = 240


def voiced_tone(f0: float, noise_db: float, seconds: float = 1.0, seed: int = 0) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    samples = int(SAMPLE_RATE * seconds)
    times = np.arange(samples) / SAMPLE_RATE
    tone = sum(np.sin(2 * np.pi * f0 * k * times) / k for k in range(1, int(16000 / f0)))
    noise = np.random.default_rng(seed).standard_normal(samples)
    signal = tone + noise * 10 ** (noise_db / 20) * tone.std() / noise.std()
    frames = samples // HOP
    return torch.from_numpy(signal), torch.full((frames,), f0, dtype=torch.float64), torch.ones(frames, dtype=torch.bool)


def test_contrast_falls_as_noise_rises():
    for f0 in (110.0, 220.0, 440.0):
        measured = [harmonic_contrast(*voiced_tone(f0, noise_db), HOP) for noise_db in (-60, -30, -15, 0)]
        for cleaner, noisier in zip(measured, measured[1:]):
            assert (cleaner > noisier).all()


def test_identical_signals_have_no_error():
    contrast = harmonic_contrast(*voiced_tone(220.0, -20), HOP)
    assert float(contrast_error(contrast, contrast)) == 0.0


def test_unvoiced_frames_are_skipped():
    signal, hz, voiced = voiced_tone(220.0, -20)
    assert torch.isnan(harmonic_contrast(signal, hz, torch.zeros_like(voiced), HOP)).all()


def test_gradient_reaches_the_signal():
    signal, hz, voiced = voiced_tone(220.0, -20)
    signal.requires_grad_(True)
    reference = harmonic_contrast(*voiced_tone(220.0, -40), HOP)
    contrast_error(harmonic_contrast(signal, hz, voiced, HOP), reference).backward()
    assert torch.isfinite(signal.grad).all() and signal.grad.abs().sum() > 0


def modulated_carrier(depth: float, f0: float = 200.0, seconds: float = 1.0) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    samples = int(SAMPLE_RATE * seconds)
    times = np.arange(samples) / SAMPLE_RATE
    signal = (1 + depth * np.cos(2 * np.pi * f0 * times)) * np.sin(2 * np.pi * 5000 * times)
    frames = samples // HOP
    return torch.from_numpy(signal), torch.full((frames,), f0, dtype=torch.float64), torch.ones(frames, dtype=torch.bool)


def test_modulation_depth_reads_the_envelope_at_f0():
    middle = MODULATION_BANDS.index((4000.0, 8000.0))
    for depth in (0.0, 0.25, 0.5):
        assert abs(float(envelope_modulation(*modulated_carrier(depth), HOP)[middle]) - depth) < 0.03


def test_modulation_ignores_unvoiced_frames():
    signal, hz, voiced = modulated_carrier(0.5)
    assert torch.isnan(envelope_modulation(signal, hz, torch.zeros_like(voiced), HOP)).all()
