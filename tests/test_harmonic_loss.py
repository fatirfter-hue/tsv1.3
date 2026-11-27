import numpy as np
import torch

from opensv_train.harmonic_loss import HarmonicNoiseLoss, harmonic_noise_ratio


def phrase():
    t = torch.arange(24000)/48000
    harmonic = sum(torch.sin(2*torch.pi*220*k*t)/k for k in range(1, 35))*.15
    noise = torch.from_numpy(np.random.default_rng(19).normal(size=len(t)).astype(np.float32))
    return harmonic, noise, torch.full((100,), 220.)


def test_harmonic_loss_supplies_a_gradient_that_corrects_excess_noise():
    harmonic, noise, f0 = phrase()
    amount = torch.tensor(.15, requires_grad=True)
    target = harmonic + noise*.03
    loss = HarmonicNoiseLoss()(harmonic+noise*amount, target, f0)
    loss.backward()
    assert torch.isfinite(amount.grad) and amount.grad > 0
    with torch.no_grad():
        improved = HarmonicNoiseLoss()(harmonic+noise*.1, target, f0)
    assert improved < loss


def test_harmonic_measure_uses_real_pitch_and_preserves_gain():
    harmonic, noise, f0 = phrase()
    signal = harmonic+noise*.01
    actual = harmonic_noise_ratio(signal, f0=f0)[:, 8:-8].mean()
    wrong = harmonic_noise_ratio(signal, f0=f0*1.4)[:, 8:-8].mean()
    assert actual > wrong+.5
    assert HarmonicNoiseLoss()(signal*.25, signal, f0) < 1e-5


def test_silence_and_unvoiced_frames_have_finite_zero_loss():
    zero = torch.zeros(24000, requires_grad=True)
    value = HarmonicNoiseLoss()(zero, zero.detach(), torch.full((100,), 220.), torch.zeros(100, dtype=torch.bool))
    value.backward()
    assert value == 0 and torch.isfinite(zero.grad).all()
