import numpy as np
import torch

from opensv_train.metrics import HOP, acoustic_metrics, group_of

SAMPLE_RATE = 48000
FRAMES = 200


def syllables() -> tuple[torch.Tensor, np.ndarray]:
    rng = np.random.default_rng(0)
    times = np.arange(FRAMES * HOP) / SAMPLE_RATE
    signal, groups = np.zeros(FRAMES * HOP), np.array(["silence"] * FRAMES, dtype=object)
    for start in range(10, FRAMES - 40, 40):
        burst = slice(start * HOP, (start + 6) * HOP)
        signal[burst] = rng.standard_normal(6 * HOP) * 0.2
        vowel = slice((start + 6) * HOP, (start + 30) * HOP)
        signal[vowel] = sum(np.sin(2 * np.pi * 220 * k * times[vowel]) / k for k in range(1, 20)) * 0.3
        groups[start:start + 6], groups[start + 6:start + 30] = "obstruent", "vowel"
    return torch.from_numpy(signal), groups


def smear(signal: torch.Tensor, width: int) -> torch.Tensor:
    kernel = torch.ones(1, 1, width, dtype=signal.dtype) / width
    return torch.nn.functional.conv1d(signal.view(1, 1, -1), kernel, padding=width // 2).view(-1)[:len(signal)]


def test_identical_audio_scores_perfectly():
    signal, groups = syllables()
    terms = acoustic_metrics(signal, signal, groups)
    assert float(terms["mcd"]) == 0.0 and float(terms["energy_error"]) == 0.0
    assert abs(float(terms["flux_ratio"]) - 1.0) < 1e-6


def test_gain_appears_as_level_bias():
    signal, groups = syllables()
    terms = acoustic_metrics(signal * 2.0, signal, groups)
    assert abs(float(terms["level_bias"]) - 6.02) < 0.1


def test_smeared_onsets_lower_the_flux_ratio():
    signal, groups = syllables()
    sharp = acoustic_metrics(signal, signal, groups)
    smeared = acoustic_metrics(smear(signal, 2401), signal, groups)
    assert float(smeared["flux_ratio_obstruent"]) < 0.9 * float(sharp["flux_ratio_obstruent"])


def test_noise_in_silence_raises_silence_bias():
    signal, groups = syllables()
    noisy = signal + torch.from_numpy(np.random.default_rng(1).standard_normal(len(signal))) * 1e-3
    assert float(acoustic_metrics(noisy, signal, groups)["silence_bias"]) > 20.0


def test_phone_categories_map_to_groups():
    assert [group_of(category) for category in ("diphthong", "nasal", "stop", "breath", "unknown")] == ["vowel", "sonorant", "obstruent", "silence", None]
