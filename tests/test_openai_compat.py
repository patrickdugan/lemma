"""Tests for optional OpenAI-compatible HTTP backend in lemma.llm."""
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import threading

import numpy as np
import pytest

import lemma as lm
from lemma import llm, verify


def _start_mock_openai(handler_fn):
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            status, reply = handler_fn(self.path, body)
            data = json.dumps(reply).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, format, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, server.server_address[1]


GOOD_CUDA = """\
// lemma: launch sq grid 1 block 4
__global__ void sq(float* ret, const float* x) {
    int i = threadIdx.x;
    ret[i] = x[i] * x[i];
}
"""


def test_openai_compat_tool_call_retry_and_submit(monkeypatch, tmp_path):
    calls = []

    def handle(_path, payload):
        calls.append(payload)
        turn = len(calls)
        if turn == 1:
            return 200, {"choices": [{"message": {
                "role": "assistant", "content": "",
                "tool_calls": [{"id": "c1", "type": "function", "function": {
                    "name": "check_kernel",
                    "arguments": json.dumps({"source": "bad cuda"}),
                }}],
            }}]}
        if turn == 2:
            return 200, {"choices": [{"message": {
                "role": "assistant", "content": "",
                "tool_calls": [{"id": "c2", "type": "function", "function": {
                    "name": "check_kernel",
                    "arguments": json.dumps({"source": GOOD_CUDA}),
                }}],
            }}]}
        return 200, {"choices": [{"message": {
            "role": "assistant", "content": "",
            "tool_calls": [{"id": "c3", "type": "function", "function": {
                "name": "submit_kernel", "arguments": "{}",
            }}],
        }}]}

    server, port = _start_mock_openai(handle)
    try:
        monkeypatch.setenv("LEMMA_OPENAI_BASE_URL", f"http://127.0.0.1:{port}/v1")
        monkeypatch.setenv("LEMMA_OPENAI_MAX_TURNS", "4")
        seen = []

        def check(src):
            seen.append(src)
            if src == "bad cuda":
                raise ValueError("syntax error")
            return "PASS"

        source, session = llm.generate(tmp_path, llm.Options("local/test", "off"), "Write CUDA.", check)
        assert source == GOOD_CUDA
        assert seen == ["bad cuda", GOOD_CUDA]
        assert (tmp_path / session).is_file()
        assert calls[0]["chat_template_kwargs"] == {"enable_thinking": False}
    finally:
        server.shutdown()


def test_openai_compat_fenced_fallback_and_verify_ready(monkeypatch, tmp_path):
    def handle(_path, _payload):
        return 200, {"choices": [{"message": {
            "role": "assistant",
            "content": f"Here is the kernel:\n```cuda\n{GOOD_CUDA}```\n",
        }}]}

    server, port = _start_mock_openai(handle)
    try:
        monkeypatch.setenv("LEMMA_OPENAI_BASE_URL", f"http://127.0.0.1:{port}")
        monkeypatch.setenv("LEMMA_OPENAI_NO_TOOLS", "1")
        monkeypatch.setattr(verify.shutil, "which", lambda name: "/usr/bin/bend" if "bend" in name else None)
        assert verify.llm_missing() is None

        checked = []
        source, session = llm.generate(tmp_path, llm.Options("local/test", "low"), "Write CUDA.",
                                       lambda s: checked.append(s) or "PASS")
        assert source.strip() == GOOD_CUDA.strip()
        assert len(checked) == 1
        assert (tmp_path / session).is_file()
    finally:
        server.shutdown()
