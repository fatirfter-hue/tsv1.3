"""Golden integer arithmetic for Flat's vocoder, independent of OpenSV parity."""
import struct

import numpy as np
import pytest
import torch

from opensv_train.dnni import Node
from opensv_train.layers import Conv, Dense, MatrixParameter


def node(kind, payload=b"", children=()):
    return Node(0, 0, kind, payload, list(children))


def matrix(integers, scales=(1.0,), fraction_bits=9):
    integers = np.asarray(integers, dtype="<i2")
    scales = np.asarray(scales, dtype="<f4")
    payload = struct.pack("<4I", 16, fraction_bits, 0, len(scales)) + scales.tobytes()
    payload += struct.pack("<2I", *integers.shape) + integers.T.tobytes()
    return node("prim4", payload)


def reference(x, coefficients, scales, fraction_bits=9, accumulate=None):
    """VCVTPS2DQ -> VPMULHRSW -> VPADDSW -> float row scaling."""
    result = []
    for frame, row in enumerate(x):
        values = []
        for channel, (weights, scale) in enumerate(zip(coefficients, scales)):
            total = 0
            for value, weight in zip(row, weights):
                activation = min(32767, max(-32768, round(float(np.float32(value * 2 ** fraction_bits)))))
                term = (activation * int(weight) + 16384) >> 15
                term = (term + 32768) % 65536 - 32768
                total = min(32767, max(-32768, total + term))
            multiplier = np.float32(scale / 2 ** fraction_bits)
            value = np.float32(total) * multiplier if accumulate is None else np.float32(float(total) * float(multiplier) + float(accumulate[frame,channel]))
            values.append(value)
        result.append(values)
    return np.asarray(result, dtype=np.float32)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable"))])
def test_fixed_point_products_saturation_and_gradients(device):
    coefficients = [[16000, 16000, -32768], [16384, -16384, 32767], [32767, 32767, -32768]]
    scales = [1.0, 0.75, 1.25]
    x = np.array([[1/512, 1/512, 0], [0.5/512, 1.5/512, -1/512], [64, 64, 64], [-90, 90, -90]], np.float32)
    layer = MatrixParameter(matrix(coefficients, scales)).to(device)
    layer.fixed_point = True
    inputs = torch.tensor(x, device=device, requires_grad=True)
    actual = layer.linear(inputs)
    np.testing.assert_array_equal(actual.detach().cpu().numpy(), reference(x, coefficients, scales))
    assert actual[0, 0] == 0  # Rounding only after the dot product would give 1/512.
    assert actual[2, 2] == 0  # Saturating just the final sum would give a different value.
    actual.square().sum().backward()
    for grad in (inputs.grad, layer.weight.grad):
        assert grad is not None and torch.isfinite(grad).all() and torch.count_nonzero(grad)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable"))])
def test_fixed_point_bias_and_convolution_taps_use_fused_accumulation(device):
    coefficients = [[16000, -16384], [12001, 22003]]
    scales = [0.7, 1.1]
    bias = np.array([0.12345, -0.12345], np.float32)
    vector = node("prim1", struct.pack("<I", 2) + bias.tobytes())
    taps = [matrix(coefficients, scales) for _ in range(3)]
    conv = Conv(node("modl1", struct.pack("<5i", 3, 2, 2, 2, 1), [*taps, vector])).to(device)
    for tap in conv.taps:
        tap.fixed_point = True
    x = np.random.default_rng(3).uniform(-2, 2, (9, 2)).astype(np.float32)
    padded = np.pad(x, ((2, 2), (0, 0)))
    frames = (len(padded) - 5) // 2 + 1
    expected = None
    for tap in range(3):
        expected = reference(padded[tap*2:tap*2 + frames*2:2], coefficients, scales, accumulate=expected)
    expected = expected + bias
    inputs = torch.tensor(x, device=device, requires_grad=True)
    actual = conv(inputs)
    np.testing.assert_array_equal(actual.detach().cpu().numpy(), expected)
    actual.square().sum().backward()
    assert torch.isfinite(inputs.grad).all() and torch.count_nonzero(inputs.grad)
    for tap in conv.taps:
        assert tap.weight.grad is not None and torch.isfinite(tap.weight.grad).all() and torch.count_nonzero(tap.weight.grad)
    dense = Dense(node("modl0", children=[taps[0], vector])).to(device)
    dense.matrix.fixed_point = True
    np.testing.assert_array_equal(dense(torch.from_numpy(x).to(device)).detach().cpu().numpy(), reference(x, coefficients, scales) + bias)


def test_float_matrix_and_legacy_path_keep_float_arithmetic():
    layer = MatrixParameter(matrix([[16000, 16000]]))
    x = torch.tensor([[1/512, 1/512]])
    assert layer.linear(x).item() == pytest.approx(2 * 16000 / 32768 / 512)
    layer.fixed_point = True
    assert layer.linear(x).item() == 0


@pytest.mark.parametrize('device',['cpu',pytest.param('cuda',marks=pytest.mark.skipif(not torch.cuda.is_available(),reason='CUDA unavailable'))])
def test_trained_weight_rounding_matches_export_at_a_float32_halfway_case(device):
    # Float32 division rounds this ratio to 8835.5. The export's float64 ratio
    # is just below the midpoint, so its actual stored coefficient is 8835.
    scale=np.float32(.7)
    weight=np.array([0x3e4146cc],np.uint32).view(np.float32)[0]
    layer=MatrixParameter(matrix([[0]],scales=[scale])).to(device)
    layer.fixed_point=True
    with torch.no_grad():layer.weight.fill_(float(weight))
    x=torch.tensor([[1.]],device=device)
    before=layer.linear(x).detach().cpu().numpy()
    layer.export()
    reloaded=MatrixParameter(layer.node).to(device);reloaded.fixed_point=True
    after=reloaded.linear(x).detach().cpu().numpy()
    np.testing.assert_array_equal(before,after)
    np.testing.assert_array_equal(after,reference(np.array([[1.]],np.float32),[[8835]],[scale]))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_cuda_kernel_matches_portable_path_on_a_separate_stream():
    from opensv_train._fixedpoint_cuda import evaluate

    generator = torch.Generator().manual_seed(23)
    activation = torch.randint(-32768, 32768, (17, 73), generator=generator, dtype=torch.int32)
    coefficients = torch.randint(-32768, 32768, (29, 73), generator=generator, dtype=torch.int32)
    expected = torch.zeros(17, 29, dtype=torch.int32)
    for column in range(73):
        term = (activation[:, column, None] * coefficients[None, :, column] + 16384) >> 15
        term = torch.where(term == 32768, -32768, term)
        expected = (expected + term).clamp(-32768, 32767)
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        actual = evaluate(activation.cuda(), coefficients.cuda(), 16)
        if actual is None:
            pytest.skip("NVRTC unavailable; portable path tested separately")
        result = actual.cpu()
    torch.testing.assert_close(result, expected, rtol=0, atol=0)
