"""Audit Lemma's BF16 support boundaries (CPU-only) and test RTX 5080 BF16 hardware/NVRTC/PyTorch support.

Usage:
  # CPU-only Lemma frontend/clang/IR BF16 audit (0 GPU VRAM):
  PYTHONPATH=. ~/lemma-venvs/lemma/bin/python benchmarks/rtx5080-wsl2/test_bf16_support.py --mode lemma-audit
  # RTX 5080 NVRTC + CuPy BF16 kernel test (requires idle GPU):
  PYTHONPATH=. ~/lemma-venvs/lemma/bin/python benchmarks/rtx5080-wsl2/test_bf16_support.py --mode nvrtc-bf16
  # RTX 5080 PyTorch BF16 eager + torch.compile test (requires idle GPU):
  PYTHONPATH=. ~/lemma-venvs/torch/bin/python benchmarks/rtx5080-wsl2/test_bf16_support.py --mode torch-bf16
"""
import argparse
import json
import os
import statistics
import time

import numpy as np


def run_lemma_audit() -> dict:
    import lemma as lm
    from lemma import clang, core

    results = {"mode": "lemma-audit", "checks": {}}

    # 1. LEMMA_DTYPE=bfloat16
    prev = os.environ.get("LEMMA_DTYPE")
    os.environ["LEMMA_DTYPE"] = "bfloat16"
    try:
        core.real_dtype()
        results["checks"]["lemma_dtype_bfloat16"] = {"supported": True}
    except Exception as e:
        results["checks"]["lemma_dtype_bfloat16"] = {"supported": False, "error": f"{type(e).__name__}: {e}"}
    finally:
        if prev is None:
            os.environ.pop("LEMMA_DTYPE", None)
        else:
            os.environ["LEMMA_DTYPE"] = prev

    # 2. NumPy / ml_dtypes bfloat16 passed to lm.tensor
    bf16_probe_src = """\
// lemma: launch bf16_add grid 1 block 256
__global__ void bf16_add(__nv_bfloat16* ret, const __nv_bfloat16* x, const __nv_bfloat16* y) {
    int i = threadIdx.x;
    ret[i] = x[i] + y[i];
}
"""
    try:
        clang.parse(bf16_probe_src)
        results["checks"]["clang_nv_bfloat16"] = {"supported": True}
    except Exception as e:
        results["checks"]["clang_nv_bfloat16"] = {"supported": False, "error": f"{type(e).__name__}: {e}"}

    bf16_typedef_src = """\
// lemma: launch bf16_short grid 1 block 256
__global__ void bf16_short(unsigned short* ret, const unsigned short* x) {
    int i = threadIdx.x;
    ret[i] = x[i];
}
"""
    try:
        clang.parse(bf16_typedef_src)
        results["checks"]["clang_uint16_storage"] = {"supported": True}
    except Exception as e:
        results["checks"]["clang_uint16_storage"] = {"supported": False, "error": f"{type(e).__name__}: {e}"}

    # 3. Inspect accepted scalar C types & Lemma float32 constants
    results["checks"]["clang_accepted_scalars"] = dict(clang._SCALARS)
    results["checks"]["gpu_packing_dtype"] = "np.float32 (hardcoded in lemma/gpu.py _Packed for reals, results, scratch)"
    results["checks"]["core_constants"] = "core.float32_literal() rounds all IR constants to FP32"
    results["checks"]["bend_model"] = "Abstract reals R (precision-agnostic; would still prove algebraic equivalence if frontend/runtime added BF16)"

    # 4. Check lm.tensor behavior with float16 input (coerced to float32)
    x16 = np.array([1.0, 2.5, -3.25], dtype=np.float16)
    t = lm.tensor(x16)
    results["checks"]["lm_tensor_from_fp16"] = {
        "input_dtype": str(x16.dtype),
        "stored_dtype": str(t.numpy().dtype),
        "note": "lm.tensor silently upcasts lower-precision float arrays to core.real_dtype() (float32)",
    }
    return results


def run_nvrtc_bf16() -> dict:
    import cupy as cp

    # Pure NVRTC BF16 kernel using native Blackwell sm_120 PTX cvt.rn.bf16.f32 / fma.rn.bf16
    # (no external header dependency) + cuda_bf16.h check if toolkit headers exist.
    ptx_bf16_src = r"""
extern "C" __global__ void bf16_affine_relu_ptx(
    unsigned short* __restrict__ out,
    const unsigned short* __restrict__ x,
    const unsigned short* __restrict__ w,
    const unsigned short* __restrict__ b,
    int n
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    unsigned int ux = ((unsigned int)x[i]) << 16;
    unsigned int uw = ((unsigned int)w[i]) << 16;
    unsigned int ub = ((unsigned int)b[i]) << 16;
    float fx = __uint_as_float(ux);
    float fw = __uint_as_float(uw);
    float fb = __uint_as_float(ub);
    float y = fx * fw + fb;
    if (y < 0.0f) y = 0.0f;
    unsigned short bf;
    asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(bf) : "f"(y));
    out[i] = bf;
}
"""
    results = {
        "mode": "nvrtc-bf16",
        "device": cp.cuda.runtime.getDeviceProperties(0)["name"].decode(),
        "compute_capability": cp.cuda.Device(0).compute_capability,
        "cupy_version": cp.__version__,
    }

    def f32_to_bf16_u16(arr: np.ndarray) -> np.ndarray:
        u32 = arr.astype(np.float32).view(np.uint32)
        rounding = np.uint32(0x7FFF) + ((u32 >> np.uint32(16)) & np.uint32(1))
        return ((u32 + rounding) >> np.uint32(16)).astype(np.uint16)

    def bf16_u16_to_f32(arr: np.ndarray) -> np.ndarray:
        return (arr.astype(np.uint32) << np.uint32(16)).view(np.float32)

    n = 1 << 20  # 1M elements
    rng = np.random.default_rng(42)
    x_u16 = f32_to_bf16_u16(rng.normal(size=n))
    w_u16 = f32_to_bf16_u16(rng.normal(size=n))
    b_u16 = f32_to_bf16_u16(rng.normal(size=n))

    mod = cp.RawModule(code=ptx_bf16_src, options=("--std=c++14",))
    kern = mod.get_function("bf16_affine_relu_ptx")
    dx, dw, db = cp.asarray(x_u16), cp.asarray(w_u16), cp.asarray(b_u16)
    dout = cp.empty(n, dtype=cp.uint16)
    grid, block = ((n + 255) // 256,), (256,)
    stream = cp.cuda.get_current_stream()

    for _ in range(10):
        kern(grid, block, (dout, dx, dw, db, np.int32(n)))
    stream.synchronize()

    times = []
    for _ in range(51):
        t0 = time.perf_counter_ns()
        kern(grid, block, (dout, dx, dw, db, np.int32(n)))
        stream.synchronize()
        times.append((time.perf_counter_ns() - t0) / 1e6)

    got_u16 = cp.asnumpy(dout)
    ref_f32 = np.maximum(bf16_u16_to_f32(x_u16) * bf16_u16_to_f32(w_u16) + bf16_u16_to_f32(b_u16), 0.0)
    ref_u16 = f32_to_bf16_u16(ref_f32)
    exact_bits = int(np.sum(got_u16 == ref_u16))
    max_diff = float(np.max(np.abs(bf16_u16_to_f32(got_u16) - bf16_u16_to_f32(ref_u16))))
    results["ptx_cvt_bf16_kernel"] = {
        "n_elements": n,
        "median_ms": round(statistics.median(times), 4),
        "effective_bw_gb_s": round((4 * n * 2) / (statistics.median(times) * 1e6), 2),
        "exact_bit_match": f"{exact_bits}/{n}",
        "max_abs_diff": max_diff,
    }

    # Test NVRTC with cuda_bf16.h from system CUDA 12.8 include path
    header_src = r"""
#include <cuda_bf16.h>
extern "C" __global__ void bf16_header_add(__nv_bfloat16* out, const __nv_bfloat16* a, const __nv_bfloat16* b, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = __hadd(a[i], b[i]);
}
"""
    try:
        mod2 = cp.RawModule(code=header_src, options=("--std=c++14", "-I/usr/local/cuda/include"))
        k2 = mod2.get_function("bf16_header_add")
        k2(grid, block, (dout, dx, dw, np.int32(n)))
        stream.synchronize()
        got2 = bf16_u16_to_f32(cp.asnumpy(dout))
        ref2 = bf16_u16_to_f32(f32_to_bf16_u16(bf16_u16_to_f32(x_u16) + bf16_u16_to_f32(w_u16)))
        results["cuda_bf16_header_nvrtc"] = {
            "compiled_and_ran": True,
            "max_abs_diff": float(np.max(np.abs(got2 - ref2))),
        }
    except Exception as e:
        results["cuda_bf16_header_nvrtc"] = {"compiled_and_ran": False, "error": f"{type(e).__name__}: {e}"}

    pool = cp.get_default_memory_pool()
    results["cupy_pool_mb"] = round(pool.total_bytes() / 1e6, 2)
    return results


def run_torch_bf16() -> dict:
    import torch

    results = {
        "mode": "torch-bf16",
        "torch_version": torch.__version__,
        "device": torch.cuda.get_device_name(0),
        "compute_capability": list(torch.cuda.get_device_capability(0)),
        "is_bf16_supported": torch.cuda.is_bf16_supported(),
    }

    # 1. BF16 GEMM (2048^3) vs FP32 GEMM (no TF32) on RTX 5080 Tensor Cores
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    M = N = K = 2048
    results["gemm_2048"] = {}
    for name, dtype in (("fp32_no_tf32", torch.float32), ("bf16", torch.bfloat16)):
        a = torch.randn(M, K, device="cuda", dtype=dtype)
        b = torch.randn(K, N, device="cuda", dtype=dtype)
        for _ in range(10):
            c = a @ b
        torch.cuda.synchronize()
        times = []
        for _ in range(51):
            t0 = time.perf_counter_ns()
            c = a @ b
            torch.cuda.synchronize()
            times.append((time.perf_counter_ns() - t0) / 1e6)
        med = statistics.median(times)
        tflops = (2 * M * N * K) / (med * 1e9)
        results["gemm_2048"][name] = {"median_ms": round(med, 4), "tflops": round(tflops, 2)}

    # 2. BF16 elementwise fused affine_relu (1M elements) eager vs torch.compile
    n = 1 << 20
    x = torch.randn(n, device="cuda", dtype=torch.bfloat16)
    w = torch.randn(n, device="cuda", dtype=torch.bfloat16)
    bias = torch.randn(n, device="cuda", dtype=torch.bfloat16)

    def affine_relu(a, b, c):
        return torch.relu(a * b + c)

    compiled = torch.compile(affine_relu, fullgraph=True)
    results["affine_relu_1m_bf16"] = {}
    for label, fn in (("eager", affine_relu), ("torch_compile", compiled)):
        out = fn(x, w, bias)
        torch.cuda.synchronize()
        for _ in range(10):
            out = fn(x, w, bias)
        torch.cuda.synchronize()
        times = []
        for _ in range(51):
            t0 = time.perf_counter_ns()
            out = fn(x, w, bias)
            torch.cuda.synchronize()
            times.append((time.perf_counter_ns() - t0) / 1e6)
        results["affine_relu_1m_bf16"][label] = {
            "median_ms": round(statistics.median(times), 4),
            "dtype": str(out.dtype),
        }

    eager_out = affine_relu(x, w, bias)
    comp_out = compiled(x, w, bias)
    diff = (eager_out.float() - comp_out.float()).abs()
    results["affine_relu_1m_bf16"]["eager_vs_compiled_max_abs_diff"] = float(diff.max().item())
    results["affine_relu_1m_bf16"]["note"] = "torch.compile fuses multiply+add in FP32 before single BF16 round vs eager double-round (<=1 BF16 ULP)"
    torch.testing.assert_close(eager_out, comp_out, rtol=2e-2, atol=1e-2)
    results["max_memory_allocated_mb"] = round(torch.cuda.max_memory_allocated() / 1e6, 2)
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["lemma-audit", "nvrtc-bf16", "torch-bf16"], required=True)
    args = parser.parse_args()
    out = {"lemma-audit": run_lemma_audit, "nvrtc-bf16": run_nvrtc_bf16, "torch-bf16": run_torch_bf16}[args.mode]()
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
