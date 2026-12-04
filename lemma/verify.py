"""Where a compiled function meets its candidate.

Each traced function gets a directory next to the file that defines it:

    .lemma/<function>-<hash of the spec>/
        spec.lm          the spec, in the core calculus
        candidate.cu     CUDA written by an LLM, exactly as it submitted it   (optional)
        candidate.session  the pi session that wrote it, if Lemma asked for it  (optional)
        rejected-1.cu    a refused cached candidate        (optional)
        LAWS.bend        the required equalities           (generated)
        PROOF.auto.bend  their checked proof, when needed  (generated)
        report.txt       what happened

A candidate runs only if the front-end can lift it and Bend accepts the
proof.  Its numbers on the tracing inputs are compared with the eager result
as a cross-check that can only warn (`NumericMismatch`).  A rejected
candidate never runs. A Pi session can check candidates within its budget.
It must explicitly submit the last passing check or compilation raises Rejected.
"""
from __future__ import annotations

from pathlib import Path
import itertools
import os
import re
import shutil
import sys
import subprocess
import tempfile
import warnings

import numpy as np

from . import core, cuda, gpu, kernels, prove, prover_overlay


class NumericMismatch(RuntimeWarning):
    """An installed candidate and the eager result differ on the tracing inputs by more than
    float32 rounding explains. A warning only: admission is decided by the proof."""


class Rejected(RuntimeError):
    """No candidate for a compiled function was proved, and none will run in its place.
    `kernel` is the specialization that was refused; its `detail` says why."""

    def __init__(self, message, kernel=None):
        super().__init__(message)
        self.kernel = kernel


def _cache_base(fn):
    return Path(os.environ.get("LEMMA_CACHE") or Path(fn.__code__.co_filename).resolve().parent / ".lemma")


def has_flat_candidate(fn, tensors):
    """The full flat spec hash decides compatibility. Input headers let a
    structured specialization skip tracing when no flat candidate can apply."""
    shapes = {}
    for name, arg in tensors:
        shape = f"{arg.kind}[{','.join(map(str, arg.shape))}]"
        shapes.setdefault(name, set()).add(shape)

    def compatible(line):
        name, _, desc = line.removeprefix("input ").partition(": ")
        shape = desc.split(" < ", 1)[0].strip()
        # The tracer appends underscores to resolve name collisions. Any
        # of those possible sources is sufficient for the full hash check.
        possible = set(shapes.get(name, ()))
        while name.endswith("_"):
            name = name[:-1]
            possible.update(shapes.get(name, ()))
        return not possible or shape in possible

    for src in _cache_base(fn).glob(f"{fn.__name__}-*/candidate.cu"):
        try:
            with (src.parent / "spec.lm").open() as f:
                for line in f:
                    if not line.startswith("input "):
                        return True
                    if not compatible(line):
                        break
                else:
                    return True
        except OSError:
            if not (src.parent / "control.lm").is_file():
                return True
    return False


def kernel_dir(fn, kernel) -> str:
    return str(_cache_base(fn) / f"{fn.__name__}-{kernel.key}")


def _write(path: str, text: str) -> None:
    try:
        with open(path) as f:
            if f.read() == text:
                return
    except OSError:
        pass
    with open(path, "w") as f:
        f.write(text)


def _read(path: str) -> str | None:
    try:
        with open(path) as f:
            return f.read()
    except OSError:
        return None


def _close(a: dict, b: dict, names) -> str | None:
    for n in names:
        x, y = np.asarray(a[n], dtype=np.float64).reshape(-1), np.asarray(b[n], dtype=np.float64).reshape(-1)
        if not np.isfinite(x).all() or not np.isfinite(y).all():
            return f"{n} has a nonfinite candidate or reference value"
        # An element is a float32 sum whose terms can be as large as the tensor's largest
        # element while it is itself near zero, so rounding is allowed for at that scale too.
        scale = float(np.max(np.abs(y), initial=0.0))
        if np.any(np.abs(x - y) > 1e-5 + 2e-3 * np.abs(y) + 1e-5 * scale):
            return f"{n} differs by up to {np.max(np.abs(x - y)):.3g}"
    return None


INSTALL = {
    "Bend": "curl -fsSL https://bend-lang.com/install.sh | sh",
    "pi": "curl -fsSL https://pi.dev/install.sh | sh   (then run `pi` and /login)",
}


def llm_missing() -> str | None:
    """What keeps the LLM from being asked, and how to install it: the pi CLI, or Bend,
    without which nothing it writes could be proved. Then only cached CUDA can run;
    without it the call raises `Rejected` with this text."""
    bend = prove.bend_binary()
    missing = [name for name, absent in (("Bend", bend is None or shutil.which(bend) is None),
                                         ("pi", not os.environ.get("LEMMA_OPENAI_BASE_URL") and shutil.which("pi") is None)) if absent]
    if not missing:
        return None
    verb = "is" if len(missing) == 1 else "are"
    lines = "".join(f"\n  {INSTALL[name]}" for name in missing)
    return (f"{' and '.join(missing)} {verb} not installed. Install {'it' if len(missing) == 1 else 'them'} with:"
            f"{lines}\nor set LEMMA_LLM=0 to run on the reference interpreter instead.")


def llm_ready() -> bool:
    return llm_missing() is None


def named_sizes(fn, d) -> list[tuple[str, str]]:
    """Texts saved for other shapes of this function that name their sizes (`// lemma: size`),
    newest first: (path, text). Such a text may be the candidate at this shape as well. That
    is for the reader and the proof to say, at this shape, like for any other candidate."""
    from . import clang
    found = []
    try:
        for path in _cache_base(fn).glob(f"{fn.__name__}-*/candidate.cu"):
            if str(path.parent) == str(d):
                continue
            text = _read(str(path))
            if text and clang._SIZE.search(text):
                found.append((path.stat().st_mtime, str(path), text))
    except OSError:
        return []
    return [(path, text) for _, path, text in sorted(found, reverse=True)]


def has_saved_text(fn, kernel) -> bool:
    """Whether there is CUDA to try for this kernel without asking for any."""
    d = kernel_dir(fn, kernel)
    return os.path.isfile(os.path.join(d, "candidate.cu")) or bool(named_sizes(fn, d))


def attach(kernel, fn, *, candidate_path=None, options, ask=True) -> None:
    """Find, verify and install a candidate for a freshly traced kernel. With `ask` off only
    saved text is tried: nothing is asked of the LLM, and a kernel that ends without proved
    CUDA is left as it came, for the caller to go on with."""
    device = os.environ.get("LEMMA_DEVICE", "auto")
    spec = kernel.ir
    if spec is None:                 # the spec has no flat IR: it runs as written, nothing else
        kernel.status, kernel.detail, kernel.dir, kernel.first = "reference", kernel.unsupported, None, None
        if not os.environ.get("LEMMA_QUIET"):
            print(f"lemma: {fn.__name__}: reference ({kernel.detail})", file=sys.stderr)
        return
    lines = [f"{fn.__name__}: {len(spec.defs)} tensors, cost {core.cost(spec):,} scalar ops"]
    d = kernel_dir(fn, kernel)
    failure = None
    try:
        os.makedirs(d, exist_ok=True)
        _write(os.path.join(d, "spec.lm"), spec.text())
    except OSError as e:
        failure = f"cache unavailable ({e})"
        lines.append(failure)
        d = None
    kernel.dir = d

    src = _read(candidate_path or os.path.join(d, "candidate.cu")) if d else None
    certificate = None
    refused = None
    elsewhere = None                 # a text for another shape that is not the candidate here, and why
    if src is None and d:
        # A text that names its sizes, saved for another shape of this function, is read and
        # proved at this one. It is the same text, byte for byte, with other numbers for its sizes.
        before = kernel.status, kernel.detail
        for path, text in named_sizes(fn, d):
            where = os.path.basename(os.path.dirname(path))
            attempt = []
            kernel.rejection = None
            certificate = _candidate(kernel, d, text, device, attempt)
            if kernel.status == "verified":
                lines.append(f"the text saved in {where} names its sizes and is read at this shape")
                lines.extend(attempt)
                try:
                    _write(os.path.join(d, "candidate.cu"), text)
                    session = _read(os.path.join(os.path.dirname(path), "candidate.session"))
                    if session is not None:
                        _write(os.path.join(d, "candidate.session"), f"{session.strip()} (in {where})\n")
                except OSError as e:
                    lines.append(f"could not cache the candidate: {e}")
                break
            # Not a candidate at this shape. That is not a refusal of anything written for it.
            why = kernel.detail + (f"\n{kernel.rejection}" if kernel.rejection else "")
            lines.append(f"the text saved in {where} is not used at this shape: {kernel.detail}")
            elsewhere = elsewhere or (text, "This text was written for another shape of this function and names "
                                            f"its sizes. At this shape it is not accepted:\n{why}")
            kernel.status, kernel.detail = before
            kernel.rejection = certificate = None
    if not ask and kernel.status != "verified" and src is None:
        kernel.first = None
        return
    if src is not None:
        kernel.rejection = None
        certificate = _candidate(kernel, d, src, device, lines)
        if not ask and kernel.status != "verified":
            kernel.status, kernel.detail, kernel.rejection = "reference", "no candidate", None
            return
        if kernel.status != "verified":
            failure = kernel.detail + (f"\n{kernel.rejection}" if kernel.rejection else "")
            refused = src, failure
            lines.append(f"rejected: {failure}")
            try:
                _write(os.path.join(d, "rejected-1.cu"), src)
            except OSError:
                pass

    online = ask and os.environ.get("LEMMA_LLM", "1") != "0"
    if kernel.status != "verified" and online and d is not None:
        if not llm_ready():
            failure = f"no CUDA was written: {llm_missing()}"
        else:
            from . import agent_workspace
            try:
                src, session = agent_workspace.propose(d, options, fn, kernel, refused or elsewhere)
                lines.append(f"submitted by pi ({options.model}), session {session}")
                kernel.rejection = None
                certificate = _candidate(kernel, d, src, device, lines)
                if kernel.status == "verified":
                    # Publish exactly the verified submission: candidate.cu is the text pi
                    # checked and profiled, byte for byte, and nothing is added to it. Which
                    # session wrote it is recorded beside it.
                    try:
                        with tempfile.NamedTemporaryFile(mode="w", dir=d, delete=False) as draft:
                            draft.write(src)
                        os.replace(draft.name, os.path.join(d, "candidate.cu"))
                        _write(os.path.join(d, "candidate.session"), session + "\n")
                    except OSError as e:
                        lines.append(f"could not cache generated candidate: {e}")
                else:
                    failure = f"submitted kernel rejected: {kernel.detail}"
            except (OSError, ValueError, subprocess.SubprocessError) as e:
                failure = str(e)
    if kernel.status == "verified" and prover_overlay.has_local_edits():
        msg = (
            "verified using local `.lemma/prover/` edits (checked by Bend in the parent process "
            "against the stock claim). If your solution is elegant and general, you can run "
            "`python -m lemma.prover_overlay --diff` and open a Tier 1 PR to contribute to Lemma "
            "(see CONTRIBUTING.md)."
        )
        lines.append(msg)
        if not os.environ.get("LEMMA_QUIET"):
            print(f"lemma: {fn.__name__}: {msg}", file=sys.stderr)
    if kernel.status != "verified":
        if online or refused:
            kernel.status, kernel.detail = "rejected", failure or "no kernel was submitted"
        elif device == "gpu":
            # Only CUDA an LLM wrote runs on the GPU. With none cached and the LLM switched
            # off there is nothing to run there, and the call does not move to the CPU quietly.
            kernel.status = "rejected"
            kernel.detail = ("LEMMA_DEVICE=gpu, but no proved CUDA is cached for this function and LEMMA_LLM=0 "
                             "keeps the LLM from writing it")
    lines.append(f"status: {kernel.status} ({kernel.detail})")
    kernel.first = None
    if d:
        proof_path = os.path.join(d, "PROOF.auto.bend")
        if certificate:
            _write(proof_path, certificate)
        else:
            # A previous proposal for this specialization may have been proved.
            try:
                os.unlink(proof_path)
            except FileNotFoundError:
                pass
        _write(os.path.join(d, "report.txt"), "\n".join(lines) + "\n")
    if not os.environ.get("LEMMA_QUIET"):
        print(f"lemma: {fn.__name__}: {kernel.status} ({kernel.detail})", file=sys.stderr)
    if kernel.status == "rejected":
        msg = f"{fn.__name__}: {kernel.detail}"
        if d and (refused or "not proven" in kernel.detail or "without submitting" in kernel.detail
                  or "submitted kernel rejected" in kernel.detail):
            msg += (
                f"\nArtifacts saved in {d}. Note: this could be a verifier false negative (valid, "
                "equivalent code that Lemma cannot prove yet). If you believe it is, you can either "
                "rewrite the kernel into a form the prover already handles, or call "
                "`lemma.propose_proof()` (or run `python -m lemma.prover_overlay` with "
                "`LEMMA_PROVER_DIR=.lemma/prover`) to edit the Tier 1 prover locally. "
                "See docs/false-negatives.md for details."
            )
        raise Rejected(msg, kernel)


NO_CLAIM = ("Bend did not derive the claim that this CUDA equals the spec. The only proof found compares the "
            "two programs element by element at this shape, after Python has evaluated them, and that is "
            "not accepted. Keep each sum the spec has as one loop, and give a private buffer that holds a "
            "tensor of spec.lm that tensor's name and shape, so that the proof can be split there.")

# Accepted (specification, candidate) pairs of this process, per prover. Functions that
# trace to the same specification and read the same candidate, such as the layers of one
# model, are the same proof obligation: Bend is asked once.
_PROVED: dict = {}


def _candidate(kernel, d, src, device, lines) -> str | None:
    spec = kernel.ir
    plan = None
    try:
        if kernels.has_launches(src):
            # The candidate states its own launches: read it with clang.
            cand, plan = kernels.lift(src, spec)
        else:
            cand = cuda.lift(src, spec)
    except cuda.Reject as e:
        kernel.status, kernel.detail = "reference", f"candidate rejected by the front-end: {e}"
        return
    launches = len(plan.launches) if plan else len(cand.defs)
    lines.append(f"candidate: {len(cand.defs)} tensors in {launches} launches, cost {core.cost(cand):,} scalar ops")
    l = None
    if prover_overlay.prover_dir() is None:
        try:
            l = prove.laws(spec, cand)
        except prove.Unsupported as e:
            kernel.status, kernel.detail = "reference", f"candidate not proven: {e}"
            return
    pair = (spec.text(), cand.text(), prove.check, prove.bend_binary(),
            os.environ.get("LEMMA_STRICT", "0"), prover_overlay.state_key())
    r = _PROVED.get(pair)
    if r is None:
        r = prove.check(spec, cand)
        if r.ok:
            _PROVED[pair] = r
    l = r.obligations or l
    if l is None:
        try:
            l = prove.laws(spec, cand)
        except prove.Unsupported:
            l = None
    if d:
        shutil.copy(os.path.join(prove.HERE, "bend", "Prelude.bend"), os.path.join(d, "Prelude.bend"))
        try:
            lemmas_src = prover_overlay.bend_library_path("Lemmas.bend")
        except ValueError:
            lemmas_src = os.path.join(prove.HERE, "bend", "Lemmas.bend")
        shutil.copy(lemmas_src, os.path.join(d, "Lemmas.bend"))
        _write(os.path.join(d, "candidate.lm"), cand.text())
        if l is not None:
            _write(os.path.join(d, "LAWS.bend"), l.text)
            _write(os.path.join(d, "PROOF.skeleton.bend"), prove.skeleton(l))
    if l is not None:
        lines.append(f"  {len(l.identical)} identical equations, {len(l.names)} proof obligations")
    custom_proof = None
    if not r.ok and (l is None or l.names) and prove.bend_binary() is not None and d:
        # Replay a previously cached PROOF.bend if present (works offline with LEMMA_LLM=0).
        cached_proof = _read(os.path.join(d, "PROOF.bend"))
        if cached_proof:
            r_cached = prove.check(spec, cand, proof=cached_proof)
            if r_cached.ok and r_cached.claim is not None:
                r = r_cached
                custom_proof = cached_proof
                lines.append("  replayed cached PROOF.bend")
    if not r.ok:
        kernel.status, kernel.detail = "reference", f"candidate not proven: {r.reason}"
        kernel.rejection = _explain(spec, cand, r)
        lines.append(r.output)
        return
    if r.claim is None:
        # Bend accepted equations that Python worked out from the two programs, not the
        # statement that the programs are equal. That is not a proof of this candidate.
        kernel.status, kernel.detail = "reference", f"candidate not proven: {NO_CLAIM}"
        kernel.rejection = NO_CLAIM
        lines.append(f"  bend: {r.reason}, but the claim itself was not derived")
        return
    lines.append(f"  bend: {r.reason}")
    if d:
        _write(os.path.join(d, "CLAIM.bend"), r.claim)  # the statement Bend checked, for a reader
    kernel.candidate = cand
    where = "gpu" if device != "cpu" and gpu.available() else "cpu"
    _install(kernel, cand, where, lines, f"proven candidate, {launches} kernels", source=src, plan=plan)
    return r.certificate or custom_proof


def _explain(spec, cand, r, limit=2000) -> str | None:
    """What the LLM is told when Bend refuses: the tensor whose equation failed, as the spec
    and as its CUDA define it, then the end of Bend's own message."""
    parts = []
    failed = re.search(r" of eq_(\w+)$", r.reason)
    if failed:
        name = failed[1]
        given = set(spec.outputs) | ({d.name for d in spec.defs} & {d.name for d in cand.defs})
        mine, theirs = _inlined(cand, name, given), _inlined(spec, name, given)
        if mine is not None and theirs is not None:
            parts.append(
                f"Bend could not prove that your {name} equals the spec's. Inside this equation every other "
                "output and every tensor you named after the spec is taken as given, so the right side must "
                "reach the left by algebra alone (associativity, commutativity, distributivity, the usual "
                "laws of exp, log, recip and relu): no inequalities, no floating-point reasoning.\n"
                f"The spec:  {_shown(spec, theirs, limit)}\n"
                f"Your CUDA, as read back:  {_shown(cand, mine, limit)}")
    if r.output:
        parts.append("Bend said (end of its message):\n" + r.output[-limit:])
    return "\n\n".join(parts) or None


def _shown(p, d, limit) -> str:
    """A definition as text, followed by the recurrences it reads: those are not written out
    in it (a value carried through a loop is a tensor of its own, `recur(...)`)."""
    defs = {x.name: x for x in p.defs}
    lines = [core.print_def(d)[:limit]]
    for name in dict.fromkeys(core.reads_of(d.body)):
        if name in defs and isinstance(defs[name].body, core.Scan):
            lines.append("    where  " + core.print_def(defs[name])[:limit])
    return "\n".join(lines)


def _inlined(p, name, given, depth=6):
    """`name`'s definition with the tensors not in `given` written out, for reading only."""
    defs = {d.name: d for d in p.defs}
    if name not in defs:
        return None
    fresh = (f"u{k}" for k in itertools.count())

    def expand(x, m, left):
        """x with index variables renamed by m and private reads written out."""
        idx = lambda e: core.subst_i(e, m)
        if isinstance(x, core.Read):
            at = tuple(map(idx, x.idx))
            d = defs.get(x.tensor)
            if d is None or x.tensor in given or left == 0 or isinstance(d.body, core.Scan):
                return core.Read(x.tensor, at)          # a recurrence is read, not written out
            return expand(d.body, dict(zip(d.vars, at)), left - 1)
        if isinstance(x, core.Reduction):
            v = next(fresh)
            return type(x)(v, core.map_size(x.size, idx), expand(x.body, {**m, x.var: core.IVar(v)}, left), expand(x.init, m, left))
        if isinstance(x, (core.Add, core.Mul)):
            return type(x)(expand(x.a, m, left), expand(x.b, m, left))
        if isinstance(x, core.Neg):
            return core.Neg(expand(x.a, m, left))
        if isinstance(x, core.Fn):
            return core.Fn(x.name, expand(x.a, m, left))
        if isinstance(x, core.Select):
            return core.Select(idx(x.i), idx(x.j), expand(x.a, m, left), expand(x.b, m, left))
        return core.subst(x, m)

    d = defs[name]
    return core.Def(d.name, d.vars, d.shape, expand(d.body, {}, depth))


def _install(kernel, prog, where, lines, what, *, source, plan=None) -> None:
    """Install the proved candidate `prog`. On the GPU it runs as `source`, the exact
    text the LLM wrote, that was lifted and proved: Lemma has no CUDA of its own to run
    instead. The proof covers the run only as far as the front-end reads that text the
    way NVRTC compiles it. `plan` holds the launches a candidate chose for itself."""
    try:
        if where == "gpu":
            launches = {} if plan is None else {"plan": plan}
            run = gpu.GpuProgram(source, prog, **launches)
            # A tensor's array is never written after it is made: the same array is the same value.
            run.immutable_inputs = True
        else:
            run = lambda inputs: core.run(prog, inputs)
    except Exception as e:                       # a kernel nvrtc will not compile is no kernel
        lines.append(f"  could not build: {e}")
        kernel.status, kernel.detail = "reference", f"{what} could not build ({e})"
        return
    # The gate is the proof, and it is about the reals. Running the candidate once on the
    # tracing inputs and comparing with what the function returned is a cross-check: float32
    # may round the two differently, so a mismatch is a warning and refuses nothing.
    if kernel.first is not None:
        inputs, expected = kernel.first
        try:
            got = run(inputs)
        except Exception as e:                   # a candidate that cannot run cannot serve a call
            lines.append(f"  failed to run on the tracing inputs: {e}")
            kernel.status, kernel.detail = "reference", f"{what} failed to run on the tracing inputs ({e})"
            return
        bad = _close(got, expected, kernel.spec.outputs)
        if bad:
            lines.append(f"  warning: numeric mismatch against the eager result on the tracing inputs: {bad}")
            warnings.warn(f"lemma: {kernel.name}: {what} and the eager result differ on the tracing inputs: "
                          f"{bad}. The candidate is installed: its proof is about real numbers, not float32.",
                          NumericMismatch, stacklevel=2)
    kernel.executor = run
    kernel.status = "verified"
    kernel.detail = f"{what} on {'the GPU' if where == 'gpu' else 'the reference interpreter'}"
