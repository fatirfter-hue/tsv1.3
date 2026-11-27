"""Regression against values captured from Flat's generated AVX2 kernels."""
from pathlib import Path

import numpy as np
import pytest
import torch

from opensv_train.native_activations import native_sigmoid, native_tanh


@pytest.mark.parametrize('device', ['cpu', pytest.param('cuda', marks=pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA unavailable'))])
def test_activations_match_native_capture_and_keep_training_gradients(device):
    capture = np.load(Path(__file__).parent / 'fixtures' / 'flat_activations.npz')
    for name, function in [('tanh', native_tanh), ('sigmoid', native_sigmoid)]:
        inputs = torch.tensor(capture['input'], device=device, requires_grad=True)
        output = function(inputs)
        np.testing.assert_array_equal(output.detach().cpu().numpy(), capture[name])
        output.sum().backward()
        expected = output * (1-output) if name == 'sigmoid' else 1-output.square()
        torch.testing.assert_close(inputs.grad, expected.detach(), rtol=0, atol=0)
        assert torch.isfinite(inputs.grad).all() and torch.count_nonzero(inputs.grad)
