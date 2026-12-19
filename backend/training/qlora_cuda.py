"""Unpack a GGUF matrix chunk directly into a PyTorch CUDA allocation.

The module borrows PyTorch's current context and stream. Compilation and
driver loading happen lazily, so CPU-only training never needs CUDA or NVRTC.
"""
import ctypes as ct
from functools import lru_cache
import operator
import os
from pathlib import Path

import torch


# GGML type -> (logical values, packed bytes) per block.
_LAYOUT = {0: (1, 4), 1: (1, 2), 30: (1, 2), 2: (32, 18), 8: (32, 34),
           12: (256, 144), 14: (256, 210)}

_SOURCE = rb"""
typedef unsigned char byte;
typedef unsigned long long index_t;

__device__ __forceinline__ unsigned short word(const byte *p) {
    return (unsigned short)(p[0] | ((unsigned)p[1] << 8));
}

__device__ __forceinline__ float half_value(const byte *p) {
    float value;
    asm("cvt.f32.f16 %0, %1;" : "=f"(value) : "h"(word(p)));
    return value;
}

__device__ __forceinline__ unsigned short bf16(float value) {
#if __CUDA_ARCH__ >= 800
    unsigned short out;
    asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(out) : "f"(value));
    return out;
#else
    unsigned bits = __float_as_uint(value);
    if ((bits & 0x7fffffffU) > 0x7f800000U) return 0x7fc0;
    return (unsigned short)((bits + 0x7fffU + ((bits >> 16) & 1U)) >> 16);
#endif
}

// Keep row chunks packed throughout the copy. Adjacent lanes read the same
// scale headers and consecutive quant bytes, then write consecutive elements.
__device__ __forceinline__ float decode(const byte *p, index_t i, unsigned type) {
    if (type == 0) {
        p += i * 4;
        return __uint_as_float(word(p) | ((unsigned)word(p + 2) << 16));
    }
    if (type == 1) return half_value(p + i * 2);
    if (type == 30) return __uint_as_float((unsigned)word(p + i * 2) << 16);
    if (type == 2) {
        const byte *b = p + (i / 32) * 18;
        int q = (int)((b[2 + i % 16] >> ((i & 16) ? 4 : 0)) & 15) - 8;
        return half_value(b) * q;
    }
    if (type == 8) {
        const byte *b = p + (i / 32) * 34;
        return half_value(b) * ((const signed char *)(b + 2))[i % 32];
    }
    unsigned j = i % 256;
    if (type == 12) {
        const byte *b = p + (i / 256) * 144;
        const byte *s = b + 4;
        unsigned g = j / 32;
        unsigned scale = g < 4 ? s[g] & 63 : (s[g + 4] & 15) | ((s[g - 4] >> 6) << 4);
        unsigned bias = g < 4 ? s[g + 4] & 63 : (s[g + 4] >> 4) | ((s[g] >> 6) << 4);
        unsigned q = (b[16 + (g / 2) * 32 + j % 32] >> ((g & 1) * 4)) & 15;
        return half_value(b) * scale * q - half_value(b + 2) * bias;
    }
    // Q6_K stores four 32-value groups in each 128-value half block.
    const byte *b = p + (i / 256) * 210;
    unsigned h = j / 128, g = (j / 32) % 4, lane = j % 32;
    unsigned lo = b[h * 64 + (g & 1) * 32 + lane] >> ((g / 2) * 4);
    unsigned hi = b[128 + h * 32 + lane] >> (g * 2);
    int q = (int)((lo & 15) | ((hi & 3) << 4)) - 32;
    int scale = ((const signed char *)(b + 192))[j / 16];
    return half_value(b + 208) * scale * q;
}

extern "C" __global__ void unpack(const byte *src, void *dst, index_t count,
                                  unsigned type, unsigned use_bf16) {
    index_t index = (index_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= count) return;
    float value = decode(src, index, type);
    if (use_bf16) ((unsigned short *)dst)[index] = bf16(value);
    else ((float *)dst)[index] = value;
}
"""


def _compiler():
    configured = os.environ.get("FYODOR_NVRTC")
    if configured:
        return ct.CDLL(str(Path(configured).resolve(strict=True)))
    # Prefer the native backend's NVRTC, then a CUDA-enabled PyTorch wheel.
    directories = [Path(__file__).resolve().parents[1], Path(torch.__file__).resolve().parent / "lib"]
    if os.name == "nt":
        for directory in directories:
            for path in sorted(directory.glob("nvrtc64_*_0.dll"), reverse=True):
                return ct.CDLL(str(path))
        raise RuntimeError("Missing NVRTC. Place the compiler and builtins DLLs beside fyodor-train.exe.")
    for directory in directories + [directories[1].parents[1] / "nvidia/cuda_nvrtc/lib"]:
        for path in sorted(directory.glob("libnvrtc.so*"), reverse=True):
            return ct.CDLL(str(path))
    return ct.CDLL("libnvrtc.so")


def _compile(arch):
    compiler = _compiler()
    compiler.nvrtcGetErrorString.restype = ct.c_char_p

    def check(code):
        if code:
            raise RuntimeError("QLoRA NVRTC failed: " + compiler.nvrtcGetErrorString(code).decode())

    if os.name == "nt":
        # NVRTC locates builtins only when compiling. Preload its exact sibling
        # after the loader's temporary DLL-directory search scope has ended.
        major, minor = ct.c_int(), ct.c_int()
        check(compiler.nvrtcVersion(ct.byref(major), ct.byref(minor)))
        builtins = f"nvrtc-builtins64_{major.value}{minor.value}.dll"
        compiler._builtins = ct.CDLL(str(Path(compiler._name).with_name(builtins)))
    program = ct.c_void_p()
    check(compiler.nvrtcCreateProgram(ct.byref(program), _SOURCE, b"fyodor_qlora.cu", 0, None, None))
    try:
        options = (ct.c_char_p * 3)(f"--gpu-architecture=sm_{arch}".encode(),
                                   b"--std=c++17", b"--fmad=false")
        result = compiler.nvrtcCompileProgram(program, len(options), options)
        size = ct.c_size_t()
        if result:
            check(compiler.nvrtcGetProgramLogSize(program, ct.byref(size)))
            log = ct.create_string_buffer(size.value)
            check(compiler.nvrtcGetProgramLog(program, log))
            raise RuntimeError("QLoRA CUDA kernel compilation failed: " + log.value.decode(errors="replace"))
        check(compiler.nvrtcGetCUBINSize(program, ct.byref(size)))
        binary = ct.create_string_buffer(size.value)
        check(compiler.nvrtcGetCUBIN(program, binary))
        return binary
    finally:
        compiler.nvrtcDestroyProgram(ct.byref(program))


@lru_cache(maxsize=1)
def _driver():
    if os.name == "nt":
        driver = ct.WinDLL("nvcuda.dll", winmode=0x800)  # LOAD_LIBRARY_SEARCH_SYSTEM32
    else:
        driver = ct.CDLL("libcuda.so.1")
    ptr = ct.c_void_p
    driver.cuLaunchKernel.argtypes = [ptr, *([ct.c_uint] * 7), ptr, ct.POINTER(ptr), ct.POINTER(ptr)]
    return driver


def _check(code, operation):
    if code:
        message = ct.c_char_p()
        _driver().cuGetErrorString(code, ct.byref(message))
        desc = message.value.decode(errors="replace") if message.value else str(code)
        raise RuntimeError(f"QLoRA {operation} failed: {desc}")


@lru_cache(maxsize=None)
def _kernel(context, arch):
    # Modules belong to the caller's active CUDA context. The driver releases
    # them with that context. No extra device or private stream is created.
    binary = _compile(arch)
    module, kernel = ct.c_void_p(), ct.c_void_p()
    driver = _driver()
    _check(driver.cuModuleLoadData(ct.byref(module), binary), "module load")
    _check(driver.cuModuleGetFunction(ct.byref(kernel), module, b"unpack"), "kernel lookup")
    return kernel


def dequant(packed, ggml_type, columns, dtype=torch.bfloat16):
    """Decode contiguous CUDA uint8 [rows, rowbytes] to [rows, columns] asynchronously."""
    ggml_type, columns = operator.index(ggml_type), operator.index(columns)
    if ggml_type not in _LAYOUT or dtype not in (torch.bfloat16, torch.float32):
        raise ValueError("Unsupported GGML storage or QLoRA CUDA output type.")
    if (not packed.is_cuda or packed.dtype != torch.uint8 or packed.ndim != 2
            or not packed.is_contiguous() or packed.layout != torch.strided):
        raise ValueError("Expected contiguous CUDA uint8 packed rows.")
    block, block_bytes = _LAYOUT[ggml_type]
    rows, row_bytes = packed.shape
    if rows <= 0 or columns <= 0 or columns % block or columns // block * block_bytes != row_bytes:
        raise ValueError("Invalid GGML packed row length or block alignment.")
    count = rows * columns
    grid = (count + 255) // 256
    if grid > 0x7fffffff:
        raise ValueError("QLoRA chunk exceeds the CUDA grid limit.")
    with torch.cuda.device(packed.device):
        stream = torch.cuda.current_stream()
        major, minor = torch.cuda.get_device_capability(packed.device)
        driver = _driver()
        context = ct.c_void_p()
        _check(driver.cuCtxGetCurrent(ct.byref(context)), "context lookup")
        if not context.value:
            raise RuntimeError("QLoRA requires an active PyTorch CUDA context.")
        kernel = _kernel(context.value, major * 10 + minor)
        output = torch.empty((rows, columns), device=packed.device, dtype=dtype)
        args = (ct.c_void_p(packed.data_ptr()), ct.c_void_p(output.data_ptr()),
                ct.c_uint64(count), ct.c_uint(ggml_type), ct.c_uint(dtype == torch.bfloat16))
        params = (ct.c_void_p * len(args))(*(ct.addressof(arg) for arg in args))
        _check(driver.cuLaunchKernel(kernel, grid, 1, 1, 256, 1, 1, 0,
                                     stream.cuda_stream, params, None), "dequantization")
        packed.record_stream(stream)
    return output
