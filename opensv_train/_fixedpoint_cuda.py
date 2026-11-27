"""Small exact CUDA evaluator, compiled with PyTorch's bundled NVRTC runtime."""
from __future__ import annotations

import ctypes as C
import ctypes.util
from functools import lru_cache
from pathlib import Path
import sys

import torch


_SOURCE = r'''
__device__ float reciprocal_sse(float value, const float *table) {
    int bits = __float_as_int(value);
    int exponent = ((bits >> 23) & 255) - 127;
    return __int_as_float(__float_as_int(table[(bits & 0x7fffff) >> 12]) - (exponent << 23));
}
extern "C" __global__ void flat_activation(const float *input, float *output,
                                          const float *table, int size, int sigmoid) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= size) return;
    float x = input[i], a = __int_as_float(__float_as_int(x) & 0x7fffffff);
    float p = fmaf(sigmoid ? 0.00818f : 0.13089f, __fmul_rn(x,x), sigmoid ? 0.14970f : 0.59984f);
    p = fmaf(p, a, sigmoid ? 0.49216f : 0.98431f);
    p = fmaf(p, a, 1.0f);
    bool inverse = sigmoid ? x >= 0 : x < 0;
    if (inverse) p = reciprocal_sse(p, table);
    float square = __fmul_rn(p,p), denominator = __fadd_rn(square,1.0f);
    output[i] = sigmoid ? reciprocal_sse(denominator,table) : __fdiv_rn(__fsub_rn(square,1.0f),denominator);
}
extern "C" __global__ void flat_accumulate(const int *input, const float *scales,
                                          const float *add, float *output, int size, int rows) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < size) output[i] = __fmaf_rn((float)input[i],scales[i % rows],add[i]);
}
extern "C" __global__ void fixed_point_linear(
    const int *input, const int *weight, int *output,
    int frames, int columns, int rows, int bits) {
    unsigned index = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned frame = index / rows, row = index % rows;
    if (frame >= frames) return;
    int total = 0;
    for (int column = 0; column < columns; ++column) {
        int value = input[frame * columns + column] * weight[column * rows + row];
        value = (value + (1 << (bits - 2))) >> (bits - 1);
        if (value == 32768) value = -32768;
        total += value;
        total = total < -32768 ? -32768 : (total > 32767 ? 32767 : total);
    }
    output[index] = total;
}
'''


def _bind(lib, name, arguments):
    fn = getattr(lib, name)
    fn.restype = C.c_int
    fn.argtypes = arguments
    return fn


@lru_cache(None)
def _kernel(device):
    """Keep the module alive in the device's primary CUDA context."""
    library_dir = Path(torch.__file__).parent / "lib"
    if sys.platform == "win32":
        candidates = sorted(library_dir.glob("nvrtc64_*.dll"))
        candidates = [p for p in candidates if ".alt." not in p.name]
        nvrtc_path = str(candidates[0]) if candidates else "nvrtc64_120_0.dll"
        driver_path = "nvcuda.dll"
    else:
        candidates = sorted((library_dir.parent.parent / "nvidia" / "cuda_nvrtc" / "lib").glob("libnvrtc.so*"))
        nvrtc_path = str(candidates[0]) if candidates else ctypes.util.find_library("nvrtc")
        driver_path = ctypes.util.find_library("cuda") or "libcuda.so.1"
    if not nvrtc_path:
        return None
    try:
        rtc, driver = C.CDLL(nvrtc_path), C.CDLL(driver_path)
    except OSError:
        return None  # The exact torch implementation remains available.

    pointer = C.c_void_p
    create = _bind(rtc, "nvrtcCreateProgram", [C.POINTER(pointer), C.c_char_p, C.c_char_p, C.c_int, pointer, pointer])
    compile_program = _bind(rtc, "nvrtcCompileProgram", [pointer, C.c_int, C.POINTER(C.c_char_p)])
    get_size = _bind(rtc, "nvrtcGetPTXSize", [pointer, C.POINTER(C.c_size_t)])
    get_ptx = _bind(rtc, "nvrtcGetPTX", [pointer, pointer])
    destroy = _bind(rtc, "nvrtcDestroyProgram", [C.POINTER(pointer)])
    load = _bind(driver, "cuModuleLoadData", [C.POINTER(pointer), pointer])
    get_function = _bind(driver, "cuModuleGetFunction", [C.POINTER(pointer), pointer, C.c_char_p])
    launch = _bind(driver, "cuLaunchKernel", [pointer, *([C.c_uint] * 7), pointer, C.POINTER(pointer), pointer])

    def check(status, operation):
        if status:
            raise RuntimeError(f"fixed-point CUDA {operation} failed (status {status})")

    program, module, function, activation, accumulate = pointer(), pointer(), pointer(), pointer(), pointer()
    check(create(C.byref(program), _SOURCE.encode(), b"fixedpoint.cu", 0, None, None), "create")
    try:
        major, minor = torch.cuda.get_device_capability(device)
        options = (C.c_char_p * 2)(f"--gpu-architecture=compute_{major}{minor}".encode(), b"--std=c++11")
        status = compile_program(program, len(options), options)
        if status:
            # Unsupported compiler/device combinations use the portable path.
            return None
        size = C.c_size_t()
        check(get_size(program, C.byref(size)), "PTX size")
        ptx = C.create_string_buffer(size.value)
        check(get_ptx(program, ptx), "PTX")
        check(load(C.byref(module), ptx), "module load")
        check(get_function(C.byref(function), module, b"fixed_point_linear"), "function lookup")
        check(get_function(C.byref(activation), module, b"flat_activation"), "activation lookup")
        check(get_function(C.byref(accumulate), module, b"flat_accumulate"), "accumulation lookup")
    finally:
        destroy(C.byref(program))
    return driver, rtc, module, function, launch, activation, accumulate


def evaluate(activation, coefficients, bits):
    """Return int32 outputs, or None if the runtime compiler is unavailable."""
    with torch.cuda.device(activation.device):
        kernel = _kernel(activation.device.index)
        if kernel is None:
            return None
        _, _, _, function, launch, _, _ = kernel
        activation = activation.contiguous()
        weights = coefficients.t().contiguous()
        frames, columns = activation.shape
        rows = coefficients.shape[0]
        output = torch.empty((frames, rows), device=activation.device, dtype=torch.int32)
        if not output.numel():
            return output
        values = [C.c_void_p(t.data_ptr()) for t in (activation, weights, output)]
        values += [C.c_int(v) for v in (frames, columns, rows, bits)]
        parameters = (C.c_void_p * len(values))(*(C.cast(C.byref(v), C.c_void_p).value for v in values))
        status = launch(function, (output.numel() + 127) // 128, 1, 1, 128, 1, 1, 0,
                        C.c_void_p(torch.cuda.current_stream(activation.device).cuda_stream), parameters, None)
        if status:
            raise RuntimeError(f"fixed-point CUDA launch failed (status {status})")
        return output


def evaluate_activation(x, table, sigmoid):
    with torch.cuda.device(x.device):
        kernel = _kernel(x.device.index)
        if kernel is None:
            return None
        _, _, _, _, launch, function, _ = kernel
        x = x.contiguous()
        output = torch.empty_like(x)
        if not x.numel():
            return output
        values = [C.c_void_p(t.data_ptr()) for t in (x, output, table)]
        values += [C.c_int(x.numel()), C.c_int(sigmoid)]
        parameters = (C.c_void_p * len(values))(*(C.cast(C.byref(v), C.c_void_p).value for v in values))
        status = launch(function, (x.numel()+255)//256, 1, 1, 256, 1, 1, 0,
                        C.c_void_p(torch.cuda.current_stream(x.device).cuda_stream), parameters, None)
        if status:
            raise RuntimeError(f"native activation CUDA launch failed (status {status})")
        return output


def evaluate_accumulation(integer, scales, add):
    with torch.cuda.device(integer.device):
        kernel = _kernel(integer.device.index)
        if kernel is None:
            return None
        _, _, _, _, launch, _, function = kernel
        add = add.contiguous()
        output = torch.empty_like(add, dtype=torch.float32)
        if not output.numel():
            return output
        values = [C.c_void_p(t.data_ptr()) for t in (integer, scales, add, output)]
        values += [C.c_int(output.numel()), C.c_int(scales.numel())]
        parameters = (C.c_void_p * len(values))(*(C.cast(C.byref(v), C.c_void_p).value for v in values))
        status = launch(function, (output.numel()+255)//256, 1, 1, 256, 1, 1, 0,
                        C.c_void_p(torch.cuda.current_stream(integer.device).cuda_stream), parameters, None)
        if status:
            raise RuntimeError(f"native accumulation CUDA launch failed (status {status})")
        return output
