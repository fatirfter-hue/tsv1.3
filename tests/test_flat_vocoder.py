"""Optional voice-dependent regression against actual Flat stage/audio captures."""
from pathlib import Path

import numpy as np
import pytest
import torch

from opensv_train.voice import load_voice
from opensv_train.vocoder import Vocoder


@pytest.mark.parametrize('device', ['cpu', pytest.param('cuda', marks=pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA unavailable'))])
def test_flat_neural_stages_waveform_and_training_gradient(voice_path, device):
    voice = load_voice(voice_path)
    if voice.info is None or Path(voice.info.models['vocoder']).stem != 'b0dbc93ad9636601a8a24425788a884e':
        pytest.skip('capture uses the SOLARIA/TSTS vocoder')
    reference = np.load(Path(__file__).parent / 'fixtures' / 'flat_vocoder.npz')
    model = Vocoder(voice.models['vocoder']).to(device).eval().requires_grad_(False)
    frames = torch.from_numpy(reference['input']).to(device)
    with torch.no_grad():
        output = model(frames)
    for name in ['normalized', 'shape', 'condition', 'modulation_parameters']:
        np.testing.assert_array_equal(output.stages[name].cpu().numpy().reshape(reference[name].shape), reference[name])
    for i in range(3):
        np.testing.assert_array_equal(output.stages['spectra'][i].cpu().numpy(), reference[f'spectra{i}'])
    for name in ['samples', 'periodic', 'aperiodic']:
        expected = reference[name].reshape(-1).astype(np.float64)
        delta = getattr(output, name).cpu().numpy().astype(np.float64) - expected
        # Separate numerical DSP tolerance from exact quantized neural checks.
        assert np.max(abs(delta)) < (1e-5 if device == 'cpu' else 7e-5), name
        assert np.linalg.norm(delta) / np.linalg.norm(expected) < (2e-5 if device == 'cpu' else 1e-4), name
    inputs = frames[:16].detach().requires_grad_(True)
    model(inputs).samples.square().mean().backward()
    assert torch.isfinite(inputs.grad).all() and torch.count_nonzero(inputs.grad[:, 2:])
