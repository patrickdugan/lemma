"""Ask an LLM, through the pi CLI, for a proposal on a specialization miss."""
from dataclasses import dataclass
import inspect
import json
import math
import os
import re
from pathlib import Path
import shutil
import subprocess
import tempfile
import textwrap
from threading import Timer
import urllib.error
import urllib.request
import warnings

from . import clang, cuda, gpu, kernels


@dataclass(frozen=True)
class Options:
    model: str
    effort: str
    token_budget: int | None = None

    def __post_init__(self):
        if not isinstance(self.model, str) or not self.model.strip():
            raise ValueError("model must be a nonempty Pi model name")
        if self.effort not in ("off", "minimal", "low", "medium", "high", "xhigh", "max"):
            raise ValueError("effort must be off, minimal, low, medium, high, xhigh, or max")
        if self.token_budget is not None and (type(self.token_budget) is not int or self.token_budget <= 0):
            raise ValueError("token_budget must be a positive number of output tokens")


class AgentCapabilityWarning(UserWarning):
    """The Pi invocation lacks terminal access or GPU profiling tools."""


def _source(fn):
    try:
        return textwrap.dedent(inspect.getsource(fn))
    except (OSError, TypeError):
        return "(Python source unavailable)"


def _instructions():
    if not clang.available():
        return f"""Optimize the following Lemma function for this traced specialization.
Use the equations in spec.lm as the correctness reference. Preserve every output
and its name. Write one kernel per tensor you keep, named after it. Try to fuse
intermediates and reduce memory traffic or arithmetic.
For long programs, prefer a small number of high-confidence fusions, such as a
single-use bias or activation into its consumer or producer. Preserve expensive
reductions across fanout and broadcasting; avoid duplicating a contraction in
many threads. The accepted subset has one guarded out[i] store per kernel, explicit
constant loop bounds and index expressions, and no CUDA libraries or intrinsics.

{cuda.__doc__}
"""
    return f"""Write fast CUDA for this traced specialization.
spec.lm says what every tensor equals and is the correctness reference. There is no
other CUDA for this function: yours is all of it. It is read back
into equations, proved equal to spec.lm, and then compiled and run on the GPU exactly as
you wrote it. If it is not understood or not proved, nothing runs: you get the reason back.

Per call the host uploads the inputs, runs your launches in order and downloads the
outputs. At these sizes a launch costs several microseconds whatever it computes, and a
thread that loops over hundreds of terms costs tens of microseconds. So:
- Use as few launches as you can. A small function fits in one launch of one block, with
  `__shared__` arrays for its intermediate tensors and `__syncthreads()` between phases.
- Use many blocks for a phase with thousands of elements. A block of such a launch may
  still keep its own `__shared__` memory and barriers.
- Spread a long sum over several threads: let c * b + r run over the terms, give each
  (element, c) pair a thread that sums over r < b, and add the a partial sums afterwards
  (a at most b). Or give each (element, r) pair a thread that sums over c < a and add the
  b partial sums afterwards: neighbouring threads then read neighbouring memory, which is
  the faster of the two when the sum reads a large buffer, and a matrix product wants a
  hundred or more such threads per output. Write the position exactly as `c * b + r`. Under such a sum a tensor is
  read at that position, in a flat buffer or along one axis. The one other form the proof
  follows is a tensor that spec.lm reads at `[k / n, k % n]`, summed in blocks of exactly
  n terms; a tensor flattened from three or more axes is summed whole.

What the proof can follow, and what it cannot yet:
- Any tensor of spec.lm may be folded into the code that uses it, and intermediate
  tensors may be laid out as you like. An accumulator may start from a bias. Terms of a
  sum or product may be written in any order.
- A sum may also be taken tile by tile: a loop at the top level of the kernel that loads a
  tile of each operand into `__shared__` memory, `__syncthreads()`, accumulates the tile's
  terms from that memory into a float declared before the loop, and `__syncthreads()` again
  as the last statement of its body. Read the tile position exactly as `tile * b + q`. Give
  each such array a shape with an axis for each part of the block number the kernel uses,
  then the tile, then its own two.
- A running value need not be computed again for every row. Where spec.lm has a sum over
  the first v0 + 1 terms for every v0 (`sum[v2:v0 + 1](...)` in a tensor with the axis v0),
  a thread may carry the total through a loop over the rows and store it at each one:
  `float s = 0.0f; for (int t = 0; t < n; t++) {{ s += x[t * 16 + c]; ret[t * 16 + c] = s; }}`.
  That is n additions where a sum for every row takes n * (n + 1) / 2. The loop runs
  between constants or sizes, the float is declared just before it and assigned at the top
  level of its body. The update of one carried float may read another in one direction, so
  an online softmax (a running maximum m, and a sum l and output o rescaled by
  `expf(m - m_new)` as m grows, divided once at the end) is proved too; start m at the
  first score, as the spec's maximum starts.
- A thread may take its lane or block apart with `/` and `%` (`threadIdx.x / 4` as a row,
  `threadIdx.x % 4` as a column) and store at the index those parts give.
- A thread may read four floats at once from an input or from a buffer an earlier launch
  wrote, when the kernel takes it as `const float*`: `float4 v = *(const float4*)(p + i);`,
  with i a multiple of 4, then `v.x`, `v.y`, `v.z`, `v.w` are p[i] to p[i + 3]. Four terms
  of a sum at consecutive positions may be written out by hand (`v.x * w.x + ... + v.w * w.w`).
  A warp whose 32 lanes each read four neighbouring floats of a long row, chunk after
  chunk (`c * 128 + lane * 4`), reads it at full speed; add the lanes' partial sums through
  `__shared__` memory.
- A thread may keep several outputs in an array of its own. Write every element in a loop
  at its counter (`for (int b = 0; b < 4; b++) acc[b] = 0.0f;`), add to it the same way
  inside the loop over the terms or over the tiles (`acc[a * 4 + b] += x[a] * y[b];`), and
  store it in loops over the same counters, at an index that has them as digits
  (`out[(row * 2 + a) * n + col * 4 + b] = acc[a * 4 + b];`). A loop that writes such an
  array reads no array it writes and assigns nothing else declared outside it.
- A sum over many terms may be split in parts across blocks, each block storing its part
  in a private buffer with the part as the first axis, and a second launch adding the
  parts: `P * m + tile * b + q` for part P, with at most as many parts as terms in a part.
- Keep every other sum a loop over the same range as in spec.lm, with nested loops in
  the same order. Do not unroll or interchange them.
- Keep constants as they are: write `x * 0.125f`, not `x / 8.0f`, and give float
  literals nine significant digits.
- When a private buffer holds exactly a tensor of spec.lm, give it that tensor's name
  and shape (`// lemma: shape t7 16 4 4`). Long proofs are split at such buffers.
- Give every other private buffer and `__shared__` array a shape as well, with one axis
  per index of the tensor it holds (partial sums: the element's axes, then the block), and
  compute its flat index row-major from those. Index arithmetic that mixes block and lane
  numbers into a position is correct but is not followed by the proof yet.
- Prefer the plainest structure that is fast. Spread only sums of several hundred terms.
- Parameters are named after the inputs and outputs of spec.lm, spelled as there.

The language your CUDA is read in:

{kernels.__doc__}
"""


LOOPS = """
spec.lm was read from the loops of the function, once for all of their iterations:
- The first index of a tensor computed inside a loop is that loop's counter, and every
  such tensor is written out for every counter, whether or not its value depends on it.
  Your CUDA need not store that. Where an equation does not mention one of its tensor's
  indices, the value is the same along that axis: compute it once and let every
  iteration read the one copy. A function that redoes the same work on every growing
  prefix of its input is usually far cheaper this way, and that is the saving to look for.
- Private buffers that hold less than a tensor of spec.lm (one copy for every counter)
  are named after what they hold, not after that tensor, and get their own shape line.
- `sum[v4:v1 + 1](...)` is a sum over the first v1 + 1 terms, and `max[v4:v1](init=a, ...)`
  the maximum of a and the first v1 terms. Write each as a loop whose bound is the thread's
  own index: `for (int j = 0; j < t + 1; j++) s += ...;`, or from 1 after an accumulator
  that starts at the first term. Keep the terms of such a loop as spec.lm has them; a
  factor that does not depend on the loop's counter may be applied once, after the loop.
- `recur(row 0: a; row v0 + 1: f(prev[...], ...))` is a value the function carries through
  its loop: a tensor with one row more than the loop has iterations, whose row 0 is what the
  value was before the loop and whose row v0 + 1 is computed from its row v0, which
  `prev[...]` reads. Do not store its rows. Carry it in a float, declared just before a loop
  over the rows and assigned at the top level of that loop's body, and store what spec.lm
  computes from it at each iteration: `float s = state[c]; for (int t = 0; t < n; t++) { s =
  0.5f * s + x[t * 16 + c]; ret[t * 16 + c] = s; }`. One float for each such tensor, and the
  update of one does not read another.
- The function returns the rows of `ret` as a tuple: ret[r] is its r-th tensor.
- The function will be called at other lengths than this one. Name the length its loop
  runs over as a size (`// lemma: size n x 1` for axis 1 of the input x) and write n
  wherever your text depends on it: in shape and launch lines, as an `int n` parameter of
  the kernels that need it, in index arithmetic and in loop bounds. The same text is then
  read and proved at every length it runs at, with no further work from you. A text with
  the length written in as a number serves this length only. `__shared__` arrays have a
  constant length in CUDA: give them room for the longest input you expect to fit a block,
  or keep what grows with n in private buffers between launches.
"""


class KernelTools:
    """One Pi run. Only the compiler owns the snapshot that submit_kernel can accept."""

    def __init__(self, check, *, propose_proof=None):
        self.check = check
        self.propose_proof = propose_proof
        self.last_valid = None
        self.submitted_source = None
        self.last_error = ""

    def call(self, name, source=None):
        if name == "submit_kernel":
            if self.last_valid is None:
                return False, "No passing check yet. Call check_kernel first."
            self.submitted_source = self.last_valid
            return True, "Submission saved. You can keep optimizing and submit again."
        if name == "propose_proof":
            if self.propose_proof is None:
                return False, "propose_proof is only available in workspace mode (LEMMA_PI_WORKSPACE=1)."
            overwrite = False
            if isinstance(source, str) and source.strip():
                try:
                    payload = json.loads(source)
                    if isinstance(payload, dict):
                        overwrite = bool(payload.get("overwrite", False))
                except ValueError:
                    pass
            try:
                return True, self.propose_proof(overwrite=overwrite)
            except Exception as e:
                return False, str(e) or type(e).__name__
        if name != "check_kernel":
            raise ValueError(f"Unknown kernel tool: {name}")
        try:
            if not isinstance(source, str) or not source.strip():
                raise ValueError("Supply the complete candidate to check_kernel.")
            detail = self.check(source)
        except Exception as e:  # a failed check is feedback, including backend/prover diagnostics
            self.last_error = str(e) or type(e).__name__
            return False, self.last_error
        self.last_valid = source
        return True, detail or "PASS"


def generate(directory, options, prompt, check, *, prepare_workspace=None, propose_proof=None):
    """Wait for Pi to finish, then return its latest explicit submission."""
    directory = Path(directory).resolve()
    sessions = directory / "pi-sessions"
    sessions.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(dir=sessions))
    (work / "transcript").mkdir()
    if prepare_workspace:
        prepare_workspace(work)
    prompt += """
Call check_kernel with the full candidate to get verification feedback. You can check as often
as useful within your budget. A failed check leaves the last passing candidate available.
Call submit_kernel() to save the last passing check. You can keep working and submit again.
If you prefer an earlier version, check that exact version again before submitting it.
Finish normally when satisfied. Lemma uses your latest explicit submission when you stop.
Ending with only text, a file, or a passing check makes compilation fail.
"""
    if options.token_budget is not None:
        prompt += f"This session has a budget of {options.token_budget} model output tokens.\n"
    tools = KernelTools(check, propose_proof=propose_proof)
    try:
        if os.environ.get("LEMMA_OPENAI_BASE_URL"):
            _run_openai_compat(work, options, prompt, tools)
        else:
            _run_pi(work, options, prompt, tools, workspace=bool(prepare_workspace))
    except (OSError, ValueError, subprocess.SubprocessError) as e:
        if tools.submitted_source is None:
            raise OSError(f"Pi ended without submitting a kernel ({work}): {e}") from e
    if tools.submitted_source is None:
        why = f" Last failed check: {tools.last_error}" if tools.last_error else ""
        raise ValueError(f"Pi ended without submitting a kernel ({work}).{why}")
    transcripts = list((work / "transcript").glob("*.jsonl"))
    if len(transcripts) != 1:
        raise OSError(f"Pi did not leave a unique resumable session in {work}")
    return tools.submitted_source, transcripts[0].relative_to(directory).as_posix()


def _capabilities(workspace):
    if not workspace:
        reason = "Pi has no terminal in this proposal mode. For flat CUDA, LEMMA_PI_WORKSPACE=1 enables shell profiling."
    elif not shutil.which("bash"):
        reason = "Pi's terminal tool requires bash, which is missing from PATH."
    elif os.environ.get("LEMMA_DEVICE") == "cpu" or not gpu.available():
        reason = "GPU profiling is unavailable for this Pi workspace: Lemma is using the CPU."
    elif not any(shutil.which(tool) for tool in ("ncu", "nsys")):
        reason = "Neither ncu nor nsys is on PATH for Pi. check_kernel can still time CUDA."
    else:
        return
    warnings.warn(reason, AgentCapabilityWarning, stacklevel=3)


def _dialogue(process, prompt, tools):
    """Pi's RPC extension dialogs carry tool arguments and their compiler-owned results."""
    def send(record):
        process.stdin.write(json.dumps(record).encode() + b"\n")
        process.stdin.flush()

    send({"type": "prompt", "message": prompt})
    failure = budget_stop = None
    for line in process.stdout:
        event = json.loads(line)
        kind = event.get("type")
        if kind == "extension_ui_request":
            if event["method"] == "editor" and event["title"] in ("check_kernel", "submit_kernel", "propose_proof"):
                ok, message = tools.call(event["title"], event.get("prefill"))
                send({"type": "extension_ui_response", "id": event["id"],
                      "value": json.dumps({"ok": ok, "message": message})})
            elif event["method"] == "setStatus" and event.get("statusKey") == "lemma-budget":
                budget_stop = event.get("statusText")
            elif event["method"] in ("editor", "input", "select", "confirm"):
                send({"type": "extension_ui_response", "id": event["id"], "cancelled": True})
        elif kind == "response":
            if not event["success"]:
                raise OSError(event.get("error", "Pi rejected the RPC command"))
            if event.get("data", {}).get("disposition") == "handled":
                break  # Pi handled the prompt without starting a run
        elif kind == "message_end" and event["message"].get("role") == "assistant":
            failure = event["message"].get("errorMessage")  # a later turn may recover
        elif kind == "agent_settled":
            break
    if budget_stop or failure:
        raise OSError(budget_stop or failure)


def _run_pi(work, options, prompt, tools, *, workspace):
    _capabilities(workspace)
    enabled = "check_kernel,submit_kernel" + (",propose_proof,read,write,edit,bash" if workspace else "")
    argv = ["pi", "--mode", "rpc", "--tools", enabled, "--no-mcp", "--no-context-files",
            "--no-extensions", "--extension", str(Path(__file__).with_name("kernel_tools.ts")),
            "--no-skills", "--session-dir", str(work / "transcript"),
            "--model", options.model, "--thinking", options.effort]
    env = dict(os.environ, LEMMA_PI_OUTPUT_TOKENS=str(options.token_budget or 0))
    timeout = float(os.environ["LEMMA_LLM_TIMEOUT"]) if "LEMMA_LLM_TIMEOUT" in os.environ else None
    if timeout is not None and (not math.isfinite(timeout) or timeout <= 0):
        raise ValueError("LEMMA_LLM_TIMEOUT must be a positive number of seconds")
    with tempfile.TemporaryFile() as errors, subprocess.Popen(
        argv, cwd=work, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=errors, env=env,
    ) as process:
        timer = Timer(timeout, process.kill) if timeout is not None else None
        if timer:
            timer.start()
        try:
            _dialogue(process, prompt, tools)
            process.stdin.close()  # orderly RPC shutdown flushes session history
            if process.wait(timeout=10) != 0:
                errors.seek(0)
                raise OSError(errors.read().decode(errors="replace").strip() or f"Pi exited with code {process.returncode}")
        except (OSError, ValueError, subprocess.SubprocessError) as e:
            if re.search(r"(?:does not support|unsupported) (?:tool|function)|"
                         r"(?:tool|function) calling (?:is )?not supported", str(e), re.I):
                warnings.warn("The selected Pi model or provider rejected tool use.", AgentCapabilityWarning)
            if timer and not timer.is_alive():
                raise TimeoutError("Pi reached its session time limit") from e
            raise
        finally:
            if timer:
                timer.cancel()
            if process.poll() is None:
                process.kill()


_CUDA_FENCE = re.compile(r"```(?:cuda|cu|cpp|c\+\+|c)?[ \t]*\r?\n(.*?)```", re.S)


def _extract_cuda_candidate(text: str) -> str | None:
    """Return the last fenced block that looks like a Lemma CUDA kernel."""
    blocks = [m.group(1).replace("\r\n", "\n").replace("\r", "\n").strip() + "\n"
              for m in _CUDA_FENCE.finditer(text or "")]
    for block in reversed(blocks):
        if "__global__" in block:
            return block
    return None


def _run_openai_compat(work, options, prompt, tools):
    """Run an OpenAI-compatible chat-completions loop (e.g., local llama-server) against KernelTools."""
    base = os.environ["LEMMA_OPENAI_BASE_URL"].strip().rstrip("/")
    if base.endswith("/chat/completions"):
        url = base
    elif base.endswith("/v1"):
        url = f"{base}/chat/completions"
    else:
        url = f"{base}/v1/chat/completions"
    api_key = os.environ.get("LEMMA_OPENAI_API_KEY", "local")
    timeout = float(os.environ.get("LEMMA_LLM_TIMEOUT", "180"))
    max_turns = int(os.environ.get("LEMMA_OPENAI_MAX_TURNS", "6"))
    use_tools = os.environ.get("LEMMA_OPENAI_NO_TOOLS", "0") != "1"
    tool_defs = [
        {
            "type": "function",
            "function": {
                "name": "check_kernel",
                "description": "Verify the complete CUDA candidate against spec.lm and Bend.",
                "parameters": {
                    "type": "object",
                    "properties": {"source": {"type": "string", "description": "Complete CUDA source file."}},
                    "required": ["source"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "submit_kernel",
                "description": "Submit the last passing CUDA candidate.",
                "parameters": {"type": "object", "properties": {}},
            },
        },
    ]
    messages = [{"role": "user", "content": prompt}]
    transcript = work / "transcript" / "session.jsonl"
    with transcript.open("w", encoding="utf-8") as log:
        log.write(json.dumps({"role": "user", "content": prompt}) + "\n")
        for _turn in range(max_turns):
            payload = {
                "model": options.model,
                "messages": messages,
                "temperature": float(os.environ.get("LEMMA_OPENAI_TEMPERATURE", "0.2")),
            }
            if options.token_budget is not None:
                payload["max_tokens"] = options.token_budget
            if options.effort == "off":
                payload["chat_template_kwargs"] = {"enable_thinking": False}
            if use_tools:
                payload["tools"] = tool_defs
                payload["tool_choice"] = "auto"
            req = urllib.request.Request(
                url,
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"},
                method="POST",
            )
            try:
                with urllib.request.urlopen(req, timeout=timeout) as resp:
                    body = json.loads(resp.read().decode("utf-8"))
            except urllib.error.HTTPError as e:
                detail = e.read().decode("utf-8", errors="replace")
                if use_tools and e.code == 400:
                    use_tools = False
                    continue
                raise OSError(f"OpenAI-compatible API error {e.code}: {detail}") from e
            except urllib.error.URLError as e:
                raise OSError(f"OpenAI-compatible API unreachable at {url}: {e}") from e

            if "choices" not in body or not body["choices"]:
                raise OSError(f"OpenAI-compatible API error: {body.get('error', body)}")
            choice = body["choices"][0]["message"]
            log.write(json.dumps({"role": "assistant", "message": choice, "usage": body.get("usage")}) + "\n")
            log.flush()
            messages.append(choice)
            tool_calls = choice.get("tool_calls") or []
            if tool_calls:
                submitted_now = False
                for tc in tool_calls:
                    fn = tc.get("function") or {}
                    name = fn.get("name", "")
                    raw_args = fn.get("arguments", "{}")
                    try:
                        parsed = json.loads(raw_args) if isinstance(raw_args, str) else (raw_args or {})
                    except ValueError:
                        parsed = {}
                    if name == "check_kernel":
                        src = parsed.get("source")
                        if isinstance(src, str):
                            src = src.replace("\r\n", "\n").replace("\r", "\n")
                        ok, msg = tools.call("check_kernel", src)
                    elif name == "submit_kernel":
                        ok, msg = tools.call("submit_kernel")
                        submitted_now = submitted_now or ok
                    else:
                        ok, msg = False, f"Unknown tool: {name}"
                    tool_msg = {"role": "tool", "tool_call_id": tc.get("id", name), "name": name,
                                "content": json.dumps({"ok": ok, "message": msg})}
                    messages.append(tool_msg)
                    log.write(json.dumps(tool_msg) + "\n")
                    log.flush()
                if submitted_now:
                    break
                continue

            # Fallback for small models that emit CUDA directly in a fenced block without tool_calls.
            candidate = _extract_cuda_candidate(choice.get("content") or "")
            if candidate is not None:
                ok, msg = tools.call("check_kernel", candidate)
                log.write(json.dumps({"role": "tool_fallback", "name": "check_kernel", "ok": ok, "message": msg}) + "\n")
                log.flush()
                if ok:
                    sub_ok, sub_msg = tools.call("submit_kernel")
                    log.write(json.dumps({"role": "tool_fallback", "name": "submit_kernel", "ok": sub_ok, "message": sub_msg}) + "\n")
                    log.flush()
                    if sub_ok:
                        break
                hint = ("" if kernels.has_launches(candidate) else
                        "\nHint: include a `// lemma: launch <kernel> grid <G> block <B>` directive so clang parses your kernel.")
                feedback = (f"check_kernel failed:\n{msg}{hint}\n\n"
                            "Fix the CUDA so it satisfies spec.lm and Lemma's CUDA subset, and return the complete "
                            "candidate (via check_kernel or a single ```cuda block).")
                messages.append({"role": "user", "content": feedback})
                log.write(json.dumps({"role": "user", "content": feedback}) + "\n")
                log.flush()
            else:
                if tools.submitted_source is not None:
                    break
                feedback = ("No CUDA candidate or check_kernel tool call was found. "
                            "Call check_kernel(source=...) or output a single ```cuda code block with the complete kernel.")
                messages.append({"role": "user", "content": feedback})
                log.write(json.dumps({"role": "user", "content": feedback}) + "\n")
                log.flush()
