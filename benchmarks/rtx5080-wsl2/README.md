# Lemma on Windows RTX 5080 Laptop 16 GB (WSL2 `Ubuntu-24.04`)

Reproducible benchmark outputs, Lean v4.34.0 / Bend 2.0.40 `--verdict` audit, BF16 hardware/frontend results, fresh local-LLM verified kernel caches/receipts, and separated upstream PR drafts.

## Contents

- [UPSTREAM_PR_DRAFTS.md](UPSTREAM_PR_DRAFTS.md) — Ready-to-submit Tier-2 PR drafts & compare links for `pr/windows-wsl2-lf`, `pr/bend-verdict-compat`, and `pr/openai-compat-backend`
- [bend_verdict_audit.md](bend_verdict_audit.md) — Lean `v4.34.0` + Bend `2.0.40` `--verdict` vs `--check-only` guarantee audit
- [run_idle_benchmarks.sh](run_idle_benchmarks.sh) — Reproducible idle-GPU FP32 + CUDA-graph + VRAM + BF16 runner
- [test_bf16_support.py](test_bf16_support.py) — Lemma BF16 audit + RTX 5080 NVRTC/CuPy & PyTorch BF16 probe
- [run_fresh_kernel.py](run_fresh_kernel.py) — Cold-cache fresh-kernel verification fixture (`fresh_affine_relu`, `LEMMA_STRICT=1`)
- `results/` — Raw idle-GPU (`0 MiB` baseline, `0%` util) FP32, CUDA-graph, VRAM, and BF16 measurements
- `fresh_kernels/inkling-2-mini/` — Full verified kernel cache, `spec.lm`, `candidate.cu`, `PROOF.auto.bend`, `report.txt`, `candidate.session`, scrubbed `session.jsonl`, and `summary.json`
- `fresh_kernels/qwen3-4b-instruct/` — Matching verified kernel cache, proof receipt, and scrubbed transcript on the identical fixture

## Idle RTX 5080 Summary (`0 MiB` baseline, Driver `577.05`, CUDA `12.9`, `LEMMA_STRICT=1`)

### FP32 Benchmarks

| Workload | Lemma (`LEMMA_STRICT=1`) | PyTorch Eager | `torch.compile` (`2.13.0+cu129`) | Tuned Baseline | VRAM (Lemma vs Torch) |
|---|---:|---:|---:|---:|---:|
| Training (MLP+Adam, 1000 steps) | **0.130 ms/step** | 0.736 ms/step | 0.672 ms/step | — | **4.96 MB** pool vs 69.21 MB res |
| Transformer Replay 8 tok (kernel / resident / host) | **0.022 / 0.182 / 0.284 ms** | 1.109 ms (res) | 0.905 ms (res) | 1.414 ms (`compile` KV cache) | **4.96 MB** pool vs 69.21 MB res |
| Transformer Replay 16 tok (kernel / resident / host) | **0.024 / 0.198 / 0.318 ms** | 2.635 ms (res) | 2.529 ms (res) | 3.027 ms (`compile` KV cache) | **4.96 MB** pool vs 69.21 MB res |
| Recurrence `lif` (1024×65536) | 1.123 ms | 59.594 ms | 31.380 ms | **0.916 ms** (32-step CUDA graph; 1/8-step: 2.160 / 1.184 ms) | **540.9 MB** pool vs 1,723.9 MB res |
| Recurrence `gated` (1024×65536) | **1.346 ms** | 30.274 ms | 41.207 ms | 1.548 ms (32-step CUDA graph; `assoc_scan`: 1.437 ms) | **809.3 MB** pool vs 1,992.3 MB res |

### BF16 Support on RTX 5080 (`sm_120`)

- **Lemma**: **Not supported** (`LEMMA_DTYPE=bfloat16` raises `ValueError`; `clang.py` rejects `__nv_bfloat16` and `unsigned short*`; `gpu.py` hardcodes `np.float32`; `lm.tensor` upcasts `float16` to FP32). Bend's abstract real model `R` is precision-agnostic.
- **NVRTC 12.9 + CuPy 14.2.0**: **Fully supported** — PTX `cvt.rn.bf16.f32` `affine_relu` (1M elems) runs in **`0.0257 ms`** (`326.93 GB/s`, `1,048,576/1,048,576` exact bit match); `#include <cuda_bf16.h>` (`__hadd`) compiles & runs with `0.0` error.
- **PyTorch `2.13.0+cu129` + Triton `3.7.1`**: **Fully supported** (`is_bf16_supported=true`, 2048³ BF16 GEMM **`49.86 TFLOPS`** / `0.3445 ms` vs FP32 no-TF32 `15.29 TFLOPS` / `1.1236 ms`; 1M BF16 `affine_relu` `0.0376 ms` compiled vs `0.0470 ms` eager).

### Fresh LLM-Generated Kernel (`fresh_affine_relu` on `(256,)` FP32, `LEMMA_STRICT=1`, Cold Cache)

| Local Model | Native Tool Calls | Turns | Compile+Verify+Run | Kernel Median | Max Abs Diff | Status |
|---|---|---:|---:|---:|---:|---|
| **`Inkling-2-Mini` (`UD-Q3_K_XL`)** | Yes | **3** | 60.51 s | **0.0306 ms** | `0.0` | **verified** |
| **`Qwen3-4B-Instruct` (`Q8_0`)** | Yes | 4 | **10.37 s** | 0.0334 ms | `0.0` | **verified** |
