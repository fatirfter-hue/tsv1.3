"""Flat's generated tanh/sigmoid approximations with training gradients."""
from functools import lru_cache

import numpy as np
import torch


@lru_cache(None)
def _reciprocal_table(device):
    # RCPPS uses the top 11 normalized mantissa bits and a 13-bit result grid.
    # Verified against the live instruction on all 2,048 mantissa buckets.
    midpoint = 1.0 + (np.arange(2048, dtype=np.float64) + 0.5) / 2048.0
    table = (np.rint(8192.0 / midpoint) / 8192.0).astype(np.float32)
    return torch.from_numpy(table).to(device)


def _reciprocal(x, table):
    bits = x.contiguous().view(torch.int32)
    index = (bits & 0x7fffff) >> 12
    exponent = ((bits >> 23) & 255) - 127
    return (table[index].view(torch.int32) - (exponent << 23)).view(torch.float32)


def _forward(x, sigmoid):
    value = x.float()
    table = _reciprocal_table(value.device)
    if value.is_cuda:
        from ._fixedpoint_cuda import evaluate_activation
        result = evaluate_activation(value, table, sigmoid)
        if result is not None:
            return result.to(x.dtype)
    c1, c2, c4 = (0.49216, 0.14970, 0.00818) if sigmoid else (0.98431, 0.59984, 0.13089)
    absolute = value.abs()
    square = value * value
    # Round once for each FMA, as in Flat's VFMADD213PS sequence.
    polynomial = (square.double() * float(np.float32(c4)) + float(np.float32(c2))).float()
    polynomial = (polynomial.double() * absolute.double() + float(np.float32(c1))).float()
    polynomial = (polynomial.double() * absolute.double() + 1.0).float()
    reciprocal = _reciprocal(polynomial, table)
    selected = torch.where(value < 0, polynomial if sigmoid else reciprocal, reciprocal if sigmoid else polynomial)
    square = selected * selected
    result = _reciprocal(square + 1.0, table) if sigmoid else (square - 1.0) / (square + 1.0)
    return result.to(x.dtype)


class _Activation(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, sigmoid):
        result = _forward(x, sigmoid)
        ctx.sigmoid = sigmoid
        ctx.save_for_backward(result)
        return result

    @staticmethod
    def backward(ctx, grad):
        (result,) = ctx.saved_tensors
        slope = result * (1.0 - result) if ctx.sigmoid else 1.0 - result.square()
        return grad * slope, None


def native_tanh(x):
    return _Activation.apply(x, False)


def native_sigmoid(x):
    return _Activation.apply(x, True)
