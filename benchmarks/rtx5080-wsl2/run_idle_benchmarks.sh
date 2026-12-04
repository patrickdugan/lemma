#!/usr/bin/env bash
# Reproducible idle-GPU FP32 + CUDA-graph + BF16 benchmark suite for RTX 5080 (WSL2)
set -euo pipefail

export PATH="$HOME/.elan/bin:$HOME/.bend/bin:/usr/local/cuda/bin:/usr/lib/wsl/lib:$PATH"
export TRITON_PTXAS_PATH="/usr/local/cuda/bin/ptxas"
export TRITON_PTXAS_BLACKWELL_PATH="/usr/local/cuda/bin/ptxas"

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
OUT_DIR="$REPO/benchmarks/rtx5080-wsl2/results"
LEMMA_PY="$HOME/lemma-venvs/lemma/bin/python"
TORCH_PY="$HOME/lemma-venvs/torch/bin/python"

mkdir -p "$OUT_DIR"
cd "$REPO"

echo "=== IDLE GPU BASELINE ==="
nvidia-smi --query-gpu=name,driver_version,memory.used,memory.free,memory.total,utilization.gpu,temperature.gpu,power.draw --format=csv | tee "$OUT_DIR/gpu_baseline.csv"

rm -rf /tmp/torchinductor_*

echo ""
echo "=== 1. FP32 TRAINING (1000 STEPS, LEMMA_STRICT=1) ==="
PYTHONPATH=. LEMMA_STRICT=1 LEMMA_LLM=0 "$LEMMA_PY" -m examples.benchmark_training --backend lemma | tee "$OUT_DIR/training_lemma.txt"
PYTHONPATH=. "$TORCH_PY" -m examples.benchmark_training --backend torch-eager | tee "$OUT_DIR/training_torch_eager.txt"
PYTHONPATH=. "$TORCH_PY" -m examples.benchmark_training --backend torch-compile | tee "$OUT_DIR/training_torch_compile.txt"

echo ""
echo "=== 2. FP32 TRANSFORMER REPLAY (8 & 16 TOKENS, LEMMA_STRICT=1) ==="
PYTHONPATH=. LEMMA_STRICT=1 LEMMA_LLM=0 "$LEMMA_PY" -m examples.benchmark_transformer --backend lemma --tokens 8 --output /tmp/tf8_lemma.npy | tee "$OUT_DIR/transformer_8_lemma.txt"
PYTHONPATH=. "$TORCH_PY" -m examples.benchmark_transformer --backend torch --tokens 8 --output /tmp/tf8_torch.npy | tee "$OUT_DIR/transformer_8_torch.txt"
PYTHONPATH=. LEMMA_STRICT=1 LEMMA_LLM=0 "$LEMMA_PY" -m examples.benchmark_transformer --backend lemma --tokens 16 --output /tmp/tf16_lemma.npy | tee "$OUT_DIR/transformer_16_lemma.txt"
PYTHONPATH=. "$TORCH_PY" -m examples.benchmark_transformer --backend torch --tokens 16 --output /tmp/tf16_torch.npy | tee "$OUT_DIR/transformer_16_torch.txt"

"$LEMMA_PY" - <<'PY' | tee "$OUT_DIR/transformer_numeric_check.txt"
import numpy as np
for n in (8, 16):
    a, b = np.load(f"/tmp/tf{n}_lemma.npy"), np.load(f"/tmp/tf{n}_torch.npy")
    diff = float(np.max(np.abs(a - b)))
    np.testing.assert_allclose(a, b, rtol=2e-5, atol=2e-6)
    print(f"tokens={n}: PASS (max_abs_diff={diff:.3e})")
PY

echo ""
echo "=== 3. FP32 RECURRENT SCANS + TUNED CUDA GRAPHS (1024 x 65536, LEMMA_STRICT=1) ==="
PYTHONPATH=. LEMMA_STRICT=1 LEMMA_LLM=0 "$LEMMA_PY" -m examples.benchmark_recurrences --backend lemma --function both | tee "$OUT_DIR/recurrences_lemma.txt"
PYTHONPATH=. "$TORCH_PY" -m examples.benchmark_recurrences --backend torch --function both | tee "$OUT_DIR/recurrences_torch.txt"

echo ""
echo "=== 4. PEAK VRAM PROFILING (IDLE GPU) ==="
PYTHONPATH=. LEMMA_STRICT=1 LEMMA_LLM=0 "$LEMMA_PY" - <<'PY' | tee "$OUT_DIR/vram_lemma.txt"
import cupy as cp, numpy as np
from examples import benchmark_training, benchmark_transformer, benchmark_recurrences

def show(label):
    pool = cp.get_default_memory_pool()
    free, total = cp.cuda.runtime.memGetInfo()
    print(f"lemma | {label:28s} | cupy_used={pool.used_bytes()/1e6:7.2f} MB | cupy_pool={pool.total_bytes()/1e6:7.2f} MB | device_used={(total-free)/1e6:7.1f} MB")

step = benchmark_training.lemma_step()
for _ in range(10):
    step()
cp.cuda.get_current_stream().synchronize()
show("training (MLP+Adam)")

rng = np.random.default_rng(42)
shapes = dict(q=(8, 16), k=(8, 16), v=(8, 16), out=(16, 8), up=(32, 16), down=(16, 32))
weights = {k: rng.normal(0, s[1] ** -.5, s).astype("float32") for k, s in shapes.items()}
inputs = rng.normal(size=(15, 2, 16, 16)).astype("float32")
benchmark_transformer.lemma_run(inputs, weights, "openai/gpt-5.4", "high")
show("transformer replay (16 tok)")

for fn_name in ("lif", "gated"):
    cp.get_default_memory_pool().free_all_blocks()
    benchmark_recurrences.lemma_run(fn_name)
    show(f"recurrence ({fn_name}, 1024x65536)")
PY

PYTHONPATH=. "$TORCH_PY" - <<'PY' | tee "$OUT_DIR/vram_torch.txt"
import torch, numpy as np
from examples import benchmark_training, benchmark_transformer, benchmark_recurrences

def show(label):
    torch.cuda.synchronize()
    alloc = torch.cuda.max_memory_allocated() / 1e6
    res = torch.cuda.max_memory_reserved() / 1e6
    free, total = torch.cuda.mem_get_info()
    print(f"torch | {label:28s} | max_alloc={alloc:7.2f} MB | max_reserved={res:7.2f} MB | device_used={(total-free)/1e6:7.1f} MB")

torch.cuda.reset_peak_memory_stats()
step = benchmark_training.torch_step(compiled=True)
for _ in range(10):
    step()
show("training (torch.compile)")

torch.cuda.empty_cache()
torch.cuda.reset_peak_memory_stats()
rng = np.random.default_rng(42)
shapes = dict(q=(8, 16), k=(8, 16), v=(8, 16), out=(16, 8), up=(32, 16), down=(16, 32))
weights = {k: rng.normal(0, s[1] ** -.5, s).astype("float32") for k, s in shapes.items()}
inputs = rng.normal(size=(15, 2, 16, 16)).astype("float32")
benchmark_transformer.torch_run(inputs, weights)
show("transformer (16 tok)")

for fn_name in ("lif", "gated"):
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    benchmark_recurrences.torch_run(fn_name)
    show(f"recurrence ({fn_name}, 1024x65536)")
PY

echo ""
echo "=== 5. BF16 SUPPORT TESTS (LEMMA + NVRTC + PYTORCH ON RTX 5080) ==="
PYTHONPATH=. "$LEMMA_PY" benchmarks/rtx5080-wsl2/test_bf16_support.py --mode lemma-audit | tee "$OUT_DIR/bf16_lemma_audit.json"
PYTHONPATH=. "$LEMMA_PY" benchmarks/rtx5080-wsl2/test_bf16_support.py --mode nvrtc-bf16 | tee "$OUT_DIR/bf16_nvrtc.json"
PYTHONPATH=. "$TORCH_PY" benchmarks/rtx5080-wsl2/test_bf16_support.py --mode torch-bf16 | tee "$OUT_DIR/bf16_torch.json"

echo ""
echo "=== ALL IDLE BENCHMARKS COMPLETE ==="
