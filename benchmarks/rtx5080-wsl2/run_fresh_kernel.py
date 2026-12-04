"""Fresh-kernel fixture (identical to Qwen3-4B test) through Lemma's OpenAI-compatible backend.

Compiles `fresh_affine_relu(x, w, b) = (x * w + b).relu()` on (256,) FP32 from a cold cache
with `LEMMA_STRICT=1` and `LEMMA_DEVICE=gpu`, preserving the full kernel cache, `spec.lm`,
`candidate.cu`, `PROOF.auto.bend`, `report.txt`, `candidate.session`, and session transcript
with local paths scrubbed.
"""
import argparse
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import os
from pathlib import Path
import re
import shutil
import statistics
import subprocess
import threading
import time

import numpy as np


def _start_wsl_bridge(target_url: str, timeout: int):
    curl_exe = "/mnt/c/Windows/System32/curl.exe"

    class BridgeHandler(BaseHTTPRequestHandler):
        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            body = self.rfile.read(length)
            proc = subprocess.run(
                [curl_exe, "-sS", "-X", "POST", f"{target_url}{self.path}",
                 "-H", "Content-Type: application/json", "--data-binary", "@-"],
                input=body, capture_output=True, timeout=timeout,
            )
            self.send_response(200 if proc.returncode == 0 else 502)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(proc.stdout if proc.returncode == 0 else proc.stderr)

        def log_message(self, format, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), BridgeHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, f"http://127.0.0.1:{server.server_address[1]}/v1"


def _scrub_paths(text: str, repo_root: Path) -> str:
    text = text.replace(str(repo_root), "<REPO_ROOT>")
    text = re.sub(r"/mnt/[a-z]/Users/[^/\s\"']+", "<HOST_HOME>", text)
    text = re.sub(r"/home/[^/\s\"']+", "<WSL_HOME>", text)
    return text


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, help="Model name/alias exposed by OpenAI-compatible server")
    parser.add_argument("--base-url", default="http://127.0.0.1:18120", help="OpenAI server base URL")
    parser.add_argument("--wsl-bridge", action="store_true", help="Bridge WSL localhost to Windows host via curl.exe")
    parser.add_argument("--effort", default="off", help="Lemma effort level (off/low/medium/high)")
    parser.add_argument("--token-budget", type=int, default=2048)
    parser.add_argument("--max-turns", type=int, default=6)
    parser.add_argument("--timeout", type=int, default=300)
    parser.add_argument("--no-tools", action="store_true")
    parser.add_argument("--out-dir", required=True, help="Directory to preserve kernel cache, proof receipt & transcript")
    args = parser.parse_args()

    out_dir = Path(args.out_dir).resolve()
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = out_dir / "lemma_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    server = None
    if args.wsl_bridge:
        server, base_url = _start_wsl_bridge(args.base_url.rstrip("/"), args.timeout)
    else:
        base_url = args.base_url.rstrip("/")

    os.environ["LEMMA_CACHE"] = str(cache_dir)
    os.environ["LEMMA_DEVICE"] = "gpu"
    os.environ["LEMMA_STRICT"] = "1"
    os.environ["LEMMA_LLM"] = "1"
    os.environ["LEMMA_OPENAI_BASE_URL"] = base_url
    os.environ["LEMMA_OPENAI_MAX_TURNS"] = str(args.max_turns)
    os.environ["LEMMA_OPENAI_TEMPERATURE"] = "0.2"
    os.environ["LEMMA_LLM_TIMEOUT"] = str(args.timeout)
    if args.no_tools:
        os.environ["LEMMA_OPENAI_NO_TOOLS"] = "1"
    else:
        os.environ.pop("LEMMA_OPENAI_NO_TOOLS", None)

    import lemma as lm
    from lemma import gpu

    @lm.compile(model=args.model, effort=args.effort, token_budget=args.token_budget)
    def fresh_affine_relu(x, w, b):
        return (x * w + b).relu()

    rng = np.random.default_rng(123)
    x_np = rng.normal(size=(256,)).astype(np.float32)
    w_np = rng.normal(size=(256,)).astype(np.float32)
    b_np = rng.normal(size=(256,)).astype(np.float32)

    summary = {
        "model": args.model,
        "effort": args.effort,
        "token_budget": args.token_budget,
        "max_turns": args.max_turns,
        "strict": True,
        "fixture": "fresh_affine_relu(x, w, b) = (x * w + b).relu() on (256,) FP32",
    }

    t0 = time.perf_counter()
    try:
        out = fresh_affine_relu(lm.tensor(x_np), lm.tensor(w_np), lm.tensor(b_np))
        summary["compile_verify_run_s"] = round(time.perf_counter() - t0, 2)
        kernel = fresh_affine_relu.last
        summary["status"] = fresh_affine_relu.status
        summary["detail"] = kernel.detail
        summary["is_gpu_program"] = isinstance(kernel.executor, gpu.GpuProgram)

        expected = np.maximum(x_np * w_np + b_np, 0.0)
        got = out.numpy()
        max_err = float(np.max(np.abs(got - expected)))
        np.testing.assert_allclose(got, expected, rtol=1e-5, atol=1e-6)
        summary["numeric_check"] = "PASS"
        summary["max_abs_diff"] = max_err

        program = kernel.executor
        stream = program.cp.cuda.get_current_stream()
        for _ in range(10):
            for launch, grid, block, views, _ in program.calls:
                launch(grid, block, views)
        stream.synchronize()
        times = []
        for _ in range(51):
            ts = time.perf_counter_ns()
            for launch, grid, block, views, _ in program.calls:
                launch(grid, block, views)
            stream.synchronize()
            times.append((time.perf_counter_ns() - ts) / 1e6)
        summary["kernel_median_ms"] = round(statistics.median(times), 4)
        summary["candidate_cu"] = (Path(kernel.dir) / "candidate.cu").read_text()
    except Exception as e:
        summary["compile_verify_run_s"] = round(time.perf_counter() - t0, 2)
        summary["status"] = "rejected"
        summary["error"] = f"{type(e).__name__}: {e}"
    finally:
        if server is not None:
            server.shutdown()

    # Count turns & scrub local paths from saved artifacts
    repo_root = Path(__file__).resolve().parents[2]
    sessions = list(cache_dir.glob("*/pi-sessions/*/transcript/session.jsonl"))
    if sessions:
        lines = [json.loads(l) for l in sessions[0].read_text().splitlines() if l.strip()]
        summary["llm_turns"] = sum(1 for l in lines if l.get("role") == "assistant")
        summary["tool_calls_used"] = any(
            bool((l.get("message") or {}).get("tool_calls"))
            for l in lines if l.get("role") == "assistant"
        )
    for p in cache_dir.rglob("*"):
        if p.is_file() and p.suffix in (".txt", ".jsonl", ".session", ".lm", ".cu", ".bend"):
            p.write_text(_scrub_paths(p.read_text(errors="replace"), repo_root), encoding="utf-8")

    summary_path = out_dir / "summary.json"
    summary_path.write_text(_scrub_paths(json.dumps(summary, indent=2), repo_root) + "\n", encoding="utf-8")
    print(summary_path.read_text())


if __name__ == "__main__":
    main()
