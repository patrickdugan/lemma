"""The Bend side: state the claim, check the proof.

What an accept means, for flat programs. `claim(spec, cand)` prints the two
programs as `bend/Kernel.bend` data and states that every output has the same
`Kernel.value` in both. `check` accepts only if Bend derives that statement.
The laws the gate obeys:

  K1  extensionality (`Kernel.ext`): an expression's value depends only on
      the tensors it reads.
  K2  prefix independence (`Kernel.climb`): later definitions cannot change
      earlier ones.
  K3  the DAG theorem (`Kernel.solves`): evaluating the definitions in order
      solves the program's equation system, so "any tensors that satisfy the
      equations" is never an empty assumption.
      K1-K3 are proved in Bend, once, for every program and every model.
  G1  the claim is a function of the two programs: no proof, lemma, hint or
      search strategy can change it (`claim`, `_Reifier`).
  G2  no accept without Bend's verdict on the claim. Verbatim equations, cut
      points, dead code and inlining are how a proof is found (`laws`,
      `glue`); Bend checks that they yield the claim, per pair.
  G3  what the kernel cannot mean is refused, not approximated: unbound index
      variables, wrong arity, literals that are not natural numbers, an empty
      maximum, constants that are not finite reals (`_Reifier`).
  G4  the model: every line of `AXIOMS` holds in the real numbers, and the
      generated hypotheses hold for this program's own sizes and index bounds.
      They are: `lt_` (an index input stays below its bound), `sz_` (a size
      is the product of two others); only for programs that take a remainder
      by b, `lo_b` (a number below b is its own remainder by b); for those
      and for programs with a recurrence, `lit_v` (the literal v is v, for v
      up to SMALL); only for a candidate that sums in
      blocks of b terms, or that takes the remainder of a variable by the
      length b of one of its sums without also taking its quotient, `dm_b`:
      for r < b, position c * b + r has quotient c and remainder r by b
      (so r % b is r, at c = 0); and, only for programs
      that take an index apart by b, `qr_b`: a number is its quotient by b
      times b plus its remainder (`_hypotheses`, `_block_lengths`,
      `_remainder_lengths`, `_digit_bases`). A gradient
      claim (`gradproof`) also states `below_c_n`, that literal index c is
      inside an axis of literal size n, for the reads its programs make at a
      constant index (`_claim`).

In Kernel.bend a real tensor, an input or one a program defines, is read at
a list of indices, one for each axis, so it may have any number of axes. The
obligations name inputs and cut tensors the same way (`t(id, [indices])`).
An index input is read at two indices and has at most two axes.

Trusted: Kernel.bend's definitions, Prelude.bend, `_Reifier`, `AXIOMS`, and
Bend's checker (run with --check-only). Assumed of the caller: reads are in
bounds and index arithmetic fits a machine integer, which the tracer and the
CUDA lifter establish for what they produce.

Equality is over the reals, stated abstractly.  Scalars are an opaque type R
with opaque operations, and a law may use only the hypotheses in `AXIOMS`:
the commutative ring laws, and a few facts about exp, log and 1/x that hold
in the reals (with 1/0 read as 0).  Float constants are opaque, sizes are
opaque natural numbers, sqrt has no laws at all.  Nothing here is about
floating point: a proof says nothing on rounding, overflow or NaN, and the
reference interpreter's inf at 1/0 is not the model's 0.

Structured programs. One fragment derives a claim in the same sense: two
row loops (`loop_claim`, `bend/Loop.bend`, `row_loops` below). The claim
prints both programs as Loop.bend data and states that `Loop.run` returns
the same rows for every input length; `Loop.align`, the loop-induction law,
is proved in Bend once; `loop_glue` is the untrusted derivation. Trusted
there: Loop.bend's definitions, the printer `loop_claim`, the four group
hypotheses in `loop_claim.HYPS`, and Bend's checker. The structured gate is
not closed by this: a pair with no derivation falls through to the routes
below, which can still accept it without a claim.

Routes that do not derive a claim and leave `Result.claim` empty: the
fixed-shape route (`_finite`), where Python evaluates both programs before
Bend sees them; control-flow graph simulation (`control_proof`); and every
loop-invariant pair outside the row-loop fragment (`relational`), where
Python evaluates both programs symbolically. LEMMA_STRICT=1 refuses all
three.
"""
from __future__ import annotations

import os
import re
import shutil
import subprocess
import tempfile
import time
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

from . import control, core, prover_overlay
from .prover_overlay import propose_proof  # noqa: F401
from .core import (Add, Const, Def, Expr, Fn, IBin, IConst, IExpr, IRead, IVar, Mul, Neg, Program,
                   Read, Select, Sum)

HERE = os.path.dirname(os.path.abspath(__file__))
FN_CODE = {name: k for k, name in enumerate(core.FNS)}   # exp log recip sqrt relu step

PRE = [
    ("R", "Data"),
    ("add", "R -> R -> R"),
    ("mul", "R -> R -> R"),
    ("neg", "R -> R"),
    ("fn", "Nat -> R -> R"),                       # fn(0n..5n) = exp log recip sqrt relu step
    ("c", "Nat -> R"),                             # c(0n) = 0, c(1n) = 1, the rest: float constants
    ("t", "Nat -> +List<Nat> -> R"),               # t(id, [i0, ..]): a real tensor's element, one index per axis
    ("ix", "Nat -> Nat -> Nat -> Nat"),            # ix(id, i0, i1): an index tensor's element
    ("io", "Nat -> Nat -> Nat -> Nat"),            # io(0n, a, b) = a / b, io(1n, a, b) = a % b
    ("n", "Nat -> Nat"),                           # n(id): a size
]
PRE_DECL = ", ".join(f"~{a}: {ty}" for a, ty in PRE)
PRE_ARGS = ", ".join(f"~{a}" for a, _ in PRE)

# The whole trusted theory.  Each line holds in the real numbers, reading
# recip(0) as 0, step(x) as [x > 0], relu(x) as max(x, 0) and Pos(x) as x > 0.
AXIOMS = [
    ("add_assoc", "@x: R -> @y: R -> @z: R -> {add(add(x, y), z) == add(x, add(y, z)) : R}"),
    ("add_comm", "@x: R -> @y: R -> {add(x, y) == add(y, x) : R}"),
    ("add_zero", "@x: R -> {add(x, c(0n)) == x : R}"),
    ("add_neg", "@x: R -> {add(x, neg(x)) == c(0n) : R}"),
    ("mul_assoc", "@x: R -> @y: R -> @z: R -> {mul(mul(x, y), z) == mul(x, mul(y, z)) : R}"),
    ("mul_comm", "@x: R -> @y: R -> {mul(x, y) == mul(y, x) : R}"),
    ("mul_one", "@x: R -> {mul(x, c(1n)) == x : R}"),
    ("distrib", "@x: R -> @y: R -> @z: R -> {mul(x, add(y, z)) == add(mul(x, y), mul(x, z)) : R}"),
    ("exp_add", "@x: R -> @y: R -> {fn(0n, add(x, y)) == mul(fn(0n, x), fn(0n, y)) : R}"),
    ("log_exp", "@x: R -> {fn(1n, fn(0n, x)) == x : R}"),
    ("recip_mul", "@x: R -> @y: R -> {fn(2n, mul(x, y)) == mul(fn(2n, x), fn(2n, y)) : R}"),
    ("recip_recip", "@x: R -> {fn(2n, fn(2n, x)) == x : R}"),
    ("relu_step", "@x: R -> {fn(4n, x) == mul(x, fn(5n, x)) : R}"),
    ("Pos", "R -> Type"),
    ("pos_exp", "@x: R -> Pos(fn(0n, x))"),
    ("pos_add", "@x: R -> @y: R -> Pos(x) -> Pos(y) -> Pos(add(x, y))"),
    ("pos_mul", "@x: R -> @y: R -> Pos(x) -> Pos(y) -> Pos(mul(x, y))"),
    ("pos_recip", "@x: R -> Pos(x) -> Pos(fn(2n, x))"),
    ("recip_cancel", "@x: R -> Pos(x) -> {mul(x, fn(2n, x)) == c(1n) : R}"),
    ("log_mul", "@x: R -> @y: R -> Pos(x) -> Pos(y) -> {fn(1n, mul(x, y)) == add(fn(1n, x), fn(1n, y)) : R}"),
    # every size is at least 1
    ("np", "Nat -> Nat"),
    ("n_succ", "@i: Nat -> {n(i) == 1n+np(i) : Nat}"),
]


class Unsupported(Exception):
    pass


@dataclass
class Laws:
    text: str                       # LAWS.bend
    names: list[str]                # laws a proof must fill, as eq_<tensor>
    identical: list[str]            # claimed tensors whose kernel is the spec's equation verbatim
    params: list[str]               # the parameter list every proof def takes (before the index variables)
    vars: dict[str, list[str]] = field(default_factory=dict)
    declarations: list[tuple[str, str]] = field(default_factory=list)
    proof_header: str = ""
    # tensor -> premises after its index variables: each is inside its axis. Only an output
    # that no definition reads has them; its law, like the claim, holds inside the output.
    bounds: dict[str, list[tuple[str, str]]] = field(default_factory=dict)
    sizes: tuple[int, ...] = ()     # the literal at each n(id) in these obligations
    # Recurrences (`recur`). `flat` is the pair of programs these obligations are about:
    # the two programs, with each recurrence in `solved` ((side, tensor) -> its definition)
    # written as its closed form. `binders` gives, for the laws that say a closed form
    # satisfies its recurrence, the index variables after the common parameters.
    flat: tuple | None = None
    solved: dict = field(default_factory=dict)
    binders: dict[str, list[str]] = field(default_factory=dict)
    # Recurrences in lockstep: tensor -> (the spec's definition, the candidate's), where the
    # candidate's has been given the spec's name. `renamed` is that renaming, new -> old.
    lockstep: dict = field(default_factory=dict)
    renamed: dict[str, str] = field(default_factory=dict)


def _nat(k: int) -> str:
    return f"{k}n"


class _Emitter:
    def __init__(self, spec: Program, cand: Program, cuts=False, also=(), *, bounded=True):
        """`also` names more tensors that the obligations treat as common to both programs
        (`recur.pair`). The claim never does: it is built without them."""
        self.spec, self.cand = spec, cand
        self.bounded = bounded
        spec_shapes = {d.name: d.shape for d in spec.defs}
        self.claimed = [d.name for d in cand.defs if d.name in spec.outputs or d.name in also or
                        (cuts and spec_shapes.get(d.name) == d.shape)]
        self.temps = {d.name for d in cand.defs} - set(self.claimed)
        reals = [i.name for i in spec.inputs if i.kind == "real"] + self.claimed
        self.tid = {name: k for k, name in enumerate(reals)}
        self.xid = {i.name: k for k, i in enumerate(i for i in spec.inputs if i.kind == "index")}
        consts: set[float] = set()
        ints: set[int] = set()
        for d in spec.defs + cand.defs:
            consts |= core.consts_of(d.body)
            ints |= core.ints_of(d.body)
        for i in spec.inputs:
            if i.bound is not None:
                ints.add(i.bound)
        if bounded:
            for name in spec.outputs:
                ints.update(spec_shapes[name])
        if any(v < 0 for v in ints):
            # n_succ says every size is at least 1; a negative literal would make it false.
            raise Unsupported("negative integer literal")
        self.cid = {0.0: 0, 1.0: 1}
        for v in sorted(consts - {0.0, 1.0}):
            self.cid[v] = len(self.cid)
        self.sid = {v: k for k, v in enumerate(sorted(ints - {0}))}
        for value in spec.inputs:
            if value.name in self.xid and len(value.shape) > 2:
                raise Unsupported(f"{value.name} has {len(value.shape)} axes; an index input has at most 2")

    def inside(self, vars, shape) -> list[tuple[str, str]]:
        """For each index variable of an output, the premise that it is inside its axis."""
        return [(f"in_{v}", f"{{Nat.is_lt({v}, {self.i(IConst(size))}) == True{{}} : Bool}}")
                for v, size in zip(vars, shape, strict=True)]

    def i(self, e: IExpr) -> str:
        if isinstance(e, IVar):
            return e.name
        if isinstance(e, IConst):
            return "0n" if e.value == 0 else f"n({_nat(self.sid[e.value])})"
        if isinstance(e, IBin):
            a, b = self.i(e.a), self.i(e.b)
            if e.op == "+":
                return f"Nat.add({a}, {b})"
            if e.op == "*":
                return f"Nat.mul({a}, {b})"
            return f"io({'0n' if e.op == '//' else '1n'}, {a}, {b})"
        if isinstance(e, IRead):
            idx = [self.i(x) for x in e.idx] + ["0n"] * (2 - len(e.idx))
            return f"ix({_nat(self.xid[e.tensor])}, {', '.join(idx)})"
        raise TypeError(e)

    prev = None     # while the step of a recurrence is printed: the row before, at given indices

    def e(self, x: Expr, side: str) -> str:
        if isinstance(x, Const):
            return f"c({_nat(self.cid[x.value])})"
        if isinstance(x, Read):
            return self.read(x.tensor, [self.i(y) for y in x.idx], side)
        if isinstance(x, core.Prev) and self.prev is not None:
            return self.prev([self.i(y) for y in x.idx], side)
        if isinstance(x, (Add, Mul, Select)):
            return self.operation(x, self.e(x.a, side), self.e(x.b, side))
        if isinstance(x, (Neg, Fn)):
            return self.operation(x, self.e(x.a, side))
        if isinstance(x, core.Reduction):
            return (f"P.sum(~R, ~{self.combine(x)}, ~({self.e(x.init, side)}), ~(+{x.var} => {self.e(x.body, side)}), "
                    f"{self.i(core.size_expr(x.size))})")
        raise Unsupported(f"{type(x).__name__} cannot be stated in a law")

    def read(self, name: str, idx: list[str], side: str) -> str:
        if name in self.tid:
            return f"t({_nat(self.tid[name])}, [{', '.join(idx)}])"
        return f"{side}_{name}({', '.join([PRE_ARGS] + idx)})"

    @staticmethod
    def combine(x: core.Reduction) -> str:
        # Over the reals max(a,b) = b + relu(a-b). CUDA uses fmaxf directly.
        return "(+a => +b => add(b, fn(4n, add(a, neg(b)))))" if isinstance(x, core.Max) else "add"

    def operation(self, x: Expr, a: str, b: str | None = None) -> str:
        if isinstance(x, Add):
            return f"add({a}, {b})"
        if isinstance(x, Mul):
            return f"mul({a}, {b})"
        if isinstance(x, Neg):
            return f"neg({a})"
        if isinstance(x, Fn):
            return f"fn({_nat(FN_CODE[x.name])}, {a})"
        if isinstance(x, Select):
            return f"P.sel(~R, Nat.is_eq({self.i(x.i)}, {self.i(x.j)}), {a}, {b})"
        raise Unsupported(f"{type(x).__name__} cannot be stated in a law")

    def define(self, d: Def, side: str) -> str:
        d = core.canon(d)
        args = "".join(f", +{v}: Nat" for v in d.vars)
        return f"def {side}_{d.name}({PRE_DECL}{args}) -> R:\n  {self.e(d.body, side)}\n"


def _validate_names(p: Program, side: str) -> None:
    available = {i.name for i in p.inputs}
    if len(available) != len(p.inputs):
        raise Unsupported(f"the {side} declares duplicate inputs")
    defined = set()
    for d in p.defs:
        if d.name in available:
            raise Unsupported(f"the {side} redefines {d.name}")
        for name in core.reads_of(d.body):
            if name not in available:
                raise Unsupported(f"the {side} reads {name} before it is defined in {d.name}")
        available.add(d.name)
        defined.add(d.name)
    if len(set(p.outputs)) != len(p.outputs):
        raise Unsupported(f"the {side} declares duplicate outputs")
    for name in p.outputs:
        if name not in defined:
            raise Unsupported(f"the {side} does not compute {name}")


def laws(spec: Program, cand: Program, *, cuts=False) -> Laws:
    """State pointwise equivalence of normalized, well-typed tensor IR.

    The tracer and CUDA lifter establish expression typing and index bounds.
    Direct IR callers must supply that same invariant. Here we also check
    the interfaces and definition order used to compose the tensor laws.
    """
    return _laws(*_proof_programs(spec, cand), cuts=cuts)


_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*\Z")
_INDEX_LIMIT = 2 ** 62      # every index value stays far inside a machine integer


def _wellformed(p: Program, side: str) -> None:
    """Refuse a program the reference interpreter would not run on every valid input.

    Checked on the whole program, dead definitions included, before anything is
    proved. Names are plain identifiers, every variable is bound, every read has
    the tensor's rank and is in bounds for all index values, no index can
    overflow, and literals are what they say. Index ranges are exact intervals:
    variables range over boxes and the index operators are monotone."""
    def fail(why):
        raise Unsupported(f"the {side} is not well-formed: {why}")

    def natural(v, what, least=0):
        if type(v) is not int or not least <= v < MAX_LITERAL:
            fail(f"{what} {v!r} is not a natural number in [{least}, 2^31)")
        return v

    shape, kind, bound = {}, {}, {}
    for i in p.inputs:
        if type(i.name) is not str or not _NAME.match(i.name) or i.name in shape:
            fail(f"input name {i.name!r}")
        if i.kind not in ("real", "index") or (i.kind == "index" and len(i.shape) > 2):
            fail(f"input {i.name} has kind {i.kind!r} and {len(i.shape)} axes")
        if i.bound is not None and (i.kind != "index" or type(i.bound) is not int or not 0 < i.bound < MAX_LITERAL):
            fail(f"input {i.name} has bound {i.bound!r}")
        shape[i.name] = tuple(natural(n, f"axis of {i.name}") for n in i.shape)
        kind[i.name], bound[i.name] = i.kind, i.bound

    def span(e, env):
        """The interval of an index expression, or None inside an empty range."""
        if isinstance(e, IVar):
            if e.name not in env:
                fail(f"index variable {e.name} is not bound")
            return env[e.name]
        if isinstance(e, IConst):
            v = natural(e.value, "index literal")
            return v, v
        if isinstance(e, IBin):
            a, b = span(e.a, env), span(e.b, env)
            if a is None or b is None:
                return None
            if e.op == "+":
                r = a[0] + b[0], a[1] + b[1]
            elif e.op == "*":
                r = a[0] * b[0], a[1] * b[1]
            elif e.op in ("//", "%"):
                if b[0] < 1:
                    fail(f"{core.pi(e)} may divide by zero")
                r = (a[0] // b[1], a[1] // b[0]) if e.op == "//" else (0, min(a[1], b[1] - 1))
            else:
                fail(f"unknown index operator {e.op!r}")
            if r[1] >= _INDEX_LIMIT:
                fail(f"{core.pi(e)} may overflow")
            return r
        if isinstance(e, IRead):
            if kind.get(e.tensor) != "index":
                fail(f"{e.tensor} is not an index input")
            if not inside(e.tensor, e.idx, env):
                return None
            return 0, (bound[e.tensor] or _INDEX_LIMIT) - 1
        fail(f"unknown index expression {type(e).__name__}")

    def inside(tensor, idx, env):
        if len(idx) != len(shape[tensor]):
            fail(f"{tensor} has {len(shape[tensor])} axes, read with {len(idx)} indices")
        live = True
        for i, n in zip(idx, shape[tensor]):
            r = span(i, env)
            if r is None:
                live = False
            elif r[1] >= n:
                fail(f"{tensor}[{', '.join(core.pi(x) for x in idx)}] may read index {r[1]} of an axis of size {n}")
        return live

    def walk(x, env, prev=None):
        """`prev` is set in the step of a recurrence: the sizes of the axes after its rows."""
        if isinstance(x, Const):
            if type(x.value) not in (int, float) or x.value != x.value or abs(x.value) == float("inf"):
                fail(f"constant {x.value!r} is not a finite real")
        elif isinstance(x, Read):
            if kind.get(x.tensor, "real") != "real" or x.tensor not in shape:
                fail(f"{x.tensor} is not a real tensor defined before it is read")
            inside(x.tensor, x.idx, env)
        elif isinstance(x, core.Prev):
            # The row before, of the tensor being defined: only a step has one.
            if prev is None:
                fail("prev is read outside the step of a recurrence")
            if len(x.idx) != len(prev):
                fail(f"prev has {len(prev)} axes, read with {len(x.idx)} indices")
            for i, n in zip(x.idx, prev):
                r = span(i, env)
                if r is not None and r[1] >= n:
                    fail(f"prev[{', '.join(core.pi(y) for y in x.idx)}] may read index {r[1]} of an axis of size {n}")
        elif isinstance(x, (Add, Mul)):
            walk(x.a, env, prev), walk(x.b, env, prev)
        elif isinstance(x, Neg):
            walk(x.a, env, prev)
        elif isinstance(x, Fn):
            if x.name not in FN_CODE:
                fail(f"unknown function {x.name!r}")
            walk(x.a, env, prev)
        elif type(x) in (Sum, core.Max) and not isinstance(x.size, int):
            # The first `size` terms, where `size` is an index expression over the variables
            # outside the reduction. The variable ranges below the largest size, so every
            # term any element counts is in bounds. With no terms the value is `init`, in the
            # interpreter and in the model alike.
            if not isinstance(x.size, core.IExpr):
                fail(f"reduction size {x.size!r}")
            count = span(x.size, env)
            walk(x.init, env, prev)
            walk(x.body, {**env, x.var: (0, count[1] - 1) if count is not None and count[1] > 0 else None}, prev)
        elif type(x) in (Sum, core.Max):
            # An empty maximum has no value: the interpreter and the model disagree on it.
            size = natural(x.size, "reduction size", 1 if isinstance(x, core.Max) else 0)
            walk(x.init, env, prev)
            walk(x.body, {**env, x.var: (0, size - 1) if size else None}, prev)
        elif isinstance(x, Select):
            span(x.i, env), span(x.j, env)
            walk(x.a, env, prev), walk(x.b, env, prev)
        else:
            # a Scan among them: a recurrence is the whole body of its definition
            fail(f"{type(x).__name__} has no meaning in the kernel")

    for d in p.defs:
        if type(d.name) is not str or not _NAME.match(d.name) or d.name in shape:
            fail(f"definition name {d.name!r}")
        if len(d.vars) != len(d.shape) or len(set(d.vars)) != len(d.vars):
            fail(f"{d.name} needs one distinct index variable per axis")
        sizes = tuple(natural(n, f"axis of {d.name}") for n in d.shape)
        env = {v: (0, n - 1) if n else None for v, n in zip(d.vars, sizes)}
        if isinstance(d.body, core.Scan):
            # A recurrence: row 0 is the base, where the row variable is 0. Every later row
            # is the step read at the row before it, so there the variable stops one short of
            # the last row. The interpreter computes exactly these rows.
            if not sizes or sizes[0] < 1:
                fail(f"{d.name} is a recurrence without a first row")
            row, rows = d.vars[0], sizes[0]
            walk(d.body.base, {**env, row: (0, 0)})
            walk(d.body.step, {**env, row: (0, rows - 2) if rows > 1 else None}, prev=sizes[1:])
        else:
            walk(d.body, env)
        shape[d.name] = sizes


def _proof_programs(spec, cand):
    _validate_names(spec, "spec")
    _validate_names(cand, "candidate")
    if set(spec.inputs) != set(cand.inputs):
        raise Unsupported("the candidate input declarations differ from the spec")
    if spec.outputs != cand.outputs:
        raise Unsupported("the candidate outputs differ from the spec")
    _wellformed(spec, "spec")
    _wellformed(cand, "candidate")
    # Keep the declared input interface, including unused inputs. Unreachable
    # intermediates have no bearing on the returned tensors.
    return tuple(Program(p.inputs, core.live(p).defs, p.outputs) for p in (spec, cand))


def _hypotheses(em, spec):
    """What a law may assume about the model: the axioms, and the facts about
    this program's own sizes and index inputs that hold on every valid input."""
    hyps = list(AXIOMS)
    for i in spec.inputs:
        if i.kind == "index" and i.bound is not None:
            if i.bound <= 0:
                # ix is a total function in Bend. A global bound ix(...) < 0
                # cannot describe an empty index tensor.
                raise Unsupported(f"cannot state a nonpositive index bound for {i.name}")
            hyps.append((f"lt_{i.name}",
                         f"@i0: Nat -> @i1: Nat -> {{Nat.is_lt(ix({_nat(em.xid[i.name])}, i0, i1), "
                         f"n({_nat(em.sid[i.bound])})) == True{{}} : Bool}}"))
    sizes = sorted(em.sid)
    for a in sizes:
        for b in sizes:
            for c2 in sizes:
                if 1 < b and 1 < c2 and a == b * c2:     # in both orders
                    hyps.append((f"sz_{a}_{b}_{c2}",
                                 f"{{n({_nat(em.sid[a])}) == Nat.mul(n({_nat(em.sid[b])}), n({_nat(em.sid[c2])})) : Nat}}"))
    for b in sorted(_block_lengths(em.cand) | _remainder_lengths(em.cand, em.sid)):
        # Position c * b + r of a sum taken b terms at a time: its quotient by b is the
        # block c and its remainder is r. Stated only for a candidate that sums that way,
        # or that takes a variable's remainder by the length of one of its sums on its
        # own, as a padded tile does (at c = 0 it says that r % b is r for r < b).
        size = f"n({_nat(em.sid[b])})"
        at = f"Nat.add(Nat.mul(c, {size}), r)"
        hyps.append((f"dm_{b}",
                     f"@c: Nat -> @r: Nat -> {{Nat.is_lt(r, {size}) == True{{}} : Bool}} -> "
                     f"{{io(0n, {at}, {size}) == c : Nat}} & {{io(1n, {at}, {size}) == r : Nat}}"))
    moduli = sorted(_moduli(spec) | _moduli(em.cand)) if em.bounded else []
    if em.bounded:
        # The value of each small literal: it is what carries "below t + 1" over to "at most
        # t", lets a sum of t + 1 terms be the sum of t terms and one more, unfolds a sum of
        # four terms that a kernel wrote out one by one (a float4), and decides a bound such
        # as "j below t below 2" by computation, where the reader folded an index on its
        # range. Bend counts in unary, so only literals up to SMALL are stated.
        for v in sorted(em.sid):
            if v <= SMALL:
                hyps.append((f"lit_{v}", f"{{n({_nat(em.sid[v])}) == {v}n : Nat}}"))
    for b in moduli:
        # A number below b is its own remainder by b. Stated only where a program takes one.
        size = f"n({_nat(em.sid[b])})"
        hyps.append((f"lo_{b}",
                     f"@r: Nat -> {{Nat.is_lt(r, {size}) == True{{}} : Bool}} -> {{io(1n, r, {size}) == r : Nat}}"))
    for b in sorted(_digit_bases(spec) | _digit_bases(em.cand)):
        # Division with remainder: k is (k / b) * b + k % b. Stated only where an index is
        # taken apart by b: it is what joins a tensor laid out in those digits back together.
        size = f"n({_nat(em.sid[b])})"
        hyps.append((f"qr_{b}",
                     f"@k: Nat -> {{Nat.add(Nat.mul(io(0n, k, {size}), {size}), io(1n, k, {size})) == k : Nat}}"))
    return hyps


SMALL = 64      # the largest literal whose value a claim states (`lit_`)


def _moduli(p: Program) -> set[int]:
    """The constants b > 1 by which `p` takes a remainder of an index."""
    found: set[int] = set()

    def gi(i):
        if isinstance(i, IBin):
            if i.op == "%" and isinstance(i.b, IConst) and i.b.value > 1:
                found.add(i.b.value)
            gi(i.a), gi(i.b)
        elif isinstance(i, IRead):
            for x in i.idx:
                gi(x)
        return i

    for d in p.defs:
        core.map_index(d.body, gi)
    return found


def _digit_bases(p: Program) -> set[int]:
    """The constants b by which `p` takes both a quotient and a remainder of an index."""
    seen: dict[str, set[int]] = {"//": set(), "%": set()}

    def gi(i):
        if isinstance(i, IBin):
            if i.op in seen and isinstance(i.b, IConst) and i.b.value > 1:
                seen[i.op].add(i.b.value)
            gi(i.a), gi(i.b)
        elif isinstance(i, IRead):
            for x in i.idx:
                gi(x)
        return i

    for d in p.defs:
        core.map_index(d.body, gi)
    return seen["//"] & seen["%"]


def _block_lengths(p: Program) -> set[int]:
    """The lengths b of the sums in `p` whose terms are read at a position `c * b + r`,
    r being the sum's own variable."""
    found: set[int] = set()

    def has(i, b, r) -> bool:
        if isinstance(i, IBin):
            if (i.op == "+" and i.b == IVar(r) and isinstance(i.a, IBin) and i.a.op == "*"
                    and isinstance(i.a.a, IVar) and i.a.b == IConst(b)):
                return True
            return has(i.a, b, r) or has(i.b, b, r)
        if isinstance(i, IRead):
            return any(has(x, b, r) for x in i.idx)
        return False

    def walk(x, sums):
        if isinstance(x, (Read, core.Prev)):
            for b, r in sums:
                if any(has(i, b, r) for i in x.idx):
                    found.add(b)
        elif isinstance(x, core.Scan):
            walk(x.base, sums), walk(x.step, sums)
        elif isinstance(x, (Add, Mul, Select)):
            walk(x.a, sums), walk(x.b, sums)
        elif isinstance(x, (Neg, Fn)):
            walk(x.a, sums)
        elif isinstance(x, core.Reduction):
            walk(x.init, sums)
            # a sum of no terms has no blocks: nothing is stated about dividing by 0
            blocks = isinstance(x, Sum) and isinstance(x.size, int) and x.size > 0
            walk(x.body, sums + [(x.size, x.var)] if blocks else sums)

    for d in p.defs:
        walk(d.body, [])
    return found


def _remainder_lengths(p: Program, sizes) -> set[int]:
    """The lengths b of the sums in `p`, where a definition of `p` also takes the remainder
    by b of one of its variables on its own: not next to that variable's quotient by b,
    which is an index taken apart into two digits (`qr_b`). b is one of the program's sizes."""
    sums: set[int] = set()
    taken: set[int] = set()

    def walk(x):
        if isinstance(x, (Add, Mul, Select)):
            walk(x.a), walk(x.b)
        elif isinstance(x, (Neg, Fn)):
            walk(x.a)
        elif isinstance(x, core.Reduction):
            if isinstance(x, Sum):
                sums.add(x.size)
            walk(x.init), walk(x.body)

    for d in p.defs:
        seen: dict[str, set] = {"//": set(), "%": set()}

        def gi(i):
            if isinstance(i, IBin):
                if i.op in seen and isinstance(i.a, IVar) and isinstance(i.b, IConst) and i.b.value > 1:
                    seen[i.op].add((i.a.name, i.b.value))
                gi(i.a), gi(i.b)
            elif isinstance(i, IRead):
                for x in i.idx:
                    gi(x)
            return i

        core.map_index(d.body, gi)
        taken |= {b for _, b in seen["%"] - seen["//"]}
        walk(d.body)
    return {b for b in sums & taken if b in sizes}


@dataclass(frozen=True, slots=True)
class Folded(Read):
    """In a candidate definition, a copy of the definition of a tensor the candidate
    claims, at an index: the CUDA stored a value and used it again. The obligations read
    the tensor there; `term` is what the candidate wrote. Untrusted: the glue proves
    `term` equal to the read, from the candidate's own equation for that tensor."""
    term: Expr = Const(0.0)


def fold(defs: list[Def], claimed) -> dict[str, Expr]:
    """For each definition of `defs` (canonical, in order), its body with every copy of an
    earlier claimed definition, instantiated at indices that are this definition's own
    variables or constants inside the claimed tensor, replaced by a `Folded` read."""
    claimed = set(claimed)
    patterns: list[Def] = []
    out = {}
    for d in defs:
        ranges = dict(zip(d.vars, d.shape))
        out[d.name] = _fold(d.body, patterns, ranges) if patterns else d.body
        if d.name in claimed and not isinstance(d.body, (Read, Const)):
            patterns.append(d)
    return out


def _fold(x: Expr, patterns: list[Def], ranges: dict[str, int]) -> Expr:
    for p in patterns:
        sub: dict[str, IExpr] = {}
        if _match(p.body, x, set(p.vars), sub, {}, ranges) and len(sub) == len(p.vars):
            ok = all(sub[v].value < n if isinstance(sub[v], IConst) else ranges[sub[v].name] <= n
                     for v, n in zip(p.vars, p.shape))
            if ok:
                return Folded(p.name, tuple(sub[v] for v in p.vars), x)
    if isinstance(x, (Add, Mul)):
        return type(x)(_fold(x.a, patterns, ranges), _fold(x.b, patterns, ranges))
    if isinstance(x, Neg):
        return Neg(_fold(x.a, patterns, ranges))
    if isinstance(x, Fn):
        return Fn(x.name, _fold(x.a, patterns, ranges))
    if isinstance(x, Select):
        return Select(x.i, x.j, _fold(x.a, patterns, ranges), _fold(x.b, patterns, ranges))
    if isinstance(x, core.Reduction):
        return type(x)(x.var, x.size, _fold(x.body, patterns, ranges), _fold(x.init, patterns, ranges))
    return x


def _match(p: Expr, x: Expr, holes: set, sub: dict, alpha: dict, ranges: dict) -> bool:
    """Does `x` equal `p` with its free variables `holes` replaced by `sub`? Each hole takes
    a free variable of the definition being folded (a key of `ranges`) or a constant."""
    if type(p) is not type(x):
        return False
    if isinstance(p, Const):
        return p.value == x.value
    if isinstance(p, Read):
        return (p.tensor == x.tensor and len(p.idx) == len(x.idx)
                and all(_match_i(a, b, holes, sub, alpha, ranges) for a, b in zip(p.idx, x.idx)))
    if isinstance(p, (Add, Mul)):
        return _match(p.a, x.a, holes, sub, alpha, ranges) and _match(p.b, x.b, holes, sub, alpha, ranges)
    if isinstance(p, Neg):
        return _match(p.a, x.a, holes, sub, alpha, ranges)
    if isinstance(p, Fn):
        return p.name == x.name and _match(p.a, x.a, holes, sub, alpha, ranges)
    if isinstance(p, Select):
        return (_match_i(p.i, x.i, holes, sub, alpha, ranges) and _match_i(p.j, x.j, holes, sub, alpha, ranges)
                and _match(p.a, x.a, holes, sub, alpha, ranges) and _match(p.b, x.b, holes, sub, alpha, ranges))
    if isinstance(p, core.Reduction):
        if isinstance(p.size, int) or isinstance(x.size, int):
            same = p.size == x.size
        else:
            same = _match_i(p.size, x.size, holes, sub, alpha, ranges)
        return (same and _match(p.init, x.init, holes, sub, alpha, ranges)
                and _match(p.body, x.body, holes, sub, {**alpha, p.var: x.var}, ranges))
    return False


def _match_i(p: IExpr, x: IExpr, holes: set, sub: dict, alpha: dict, ranges: dict) -> bool:
    if isinstance(p, IVar):
        if p.name in alpha:
            return x == IVar(alpha[p.name])
        if p.name not in holes:
            return False
        if not (isinstance(x, IConst) or (isinstance(x, IVar) and x.name in ranges and x.name not in alpha.values())):
            return False
        if p.name in sub:
            return sub[p.name] == x
        sub[p.name] = x
        return True
    if type(p) is not type(x):
        return False
    if isinstance(p, IConst):
        return p.value == x.value
    if isinstance(p, IBin):
        return (p.op == x.op and _match_i(p.a, x.a, holes, sub, alpha, ranges)
                and _match_i(p.b, x.b, holes, sub, alpha, ranges))
    if isinstance(p, IRead):
        return (p.tensor == x.tensor and len(p.idx) == len(x.idx)
                and all(_match_i(a, b, holes, sub, alpha, ranges) for a, b in zip(p.idx, x.idx)))
    return False


def _laws(spec, cand, *, cuts=False, bounded=True):
    """Unbounded obligations reproduce the interface of certificates saved before output bounds."""
    from . import recur

    # The tables (which number names which tensor, constant and size) are the claim's own,
    # from the programs as they are. The obligations are about the programs with each
    # recurrence that has a closed form written as that plain definition (`recur`).
    # A candidate recurrence without a closed form is taken to follow one of the spec's, row
    # for row, under that one's name: a tensor both programs then have (`recur.pair`).
    pairs = recur.pair(spec, cand)
    cand = recur.rename(cand, pairs)
    em = _Emitter(spec, cand, cuts, also=set(pairs.values()), bounded=bounded)
    solved = {}
    lockstep = {name: (spec.get(name), cand.get(name)) for name in pairs.values()}
    (spec, found), (cand, also) = recur.flatten(spec), recur.flatten(cand)
    solved.update({("S", name): d for name, d in found.items()})
    solved.update({("C", name): d for name, d in also.items()})
    for p in (spec, cand):
        for d in p.defs:
            if isinstance(d.body, core.Scan) and d.name not in lockstep:
                raise Unsupported(f"the recurrence {d.name} has no closed form, and no recurrence of the "
                                  "other program to follow")
    sdefs = {d.name: d for d in spec.defs}
    cdefs = {d.name: d for d in cand.defs}
    for name in em.claimed:
        if cdefs[name].shape != sdefs[name].shape:
            raise Unsupported(f"{name} has shape {cdefs[name].shape}, the spec says {sdefs[name].shape}")

    # A same-spelled private read alone says nothing about its producer.
    shared = set(em.tid) | set(em.xid)
    verbatim = set()
    for d in cand.defs:
        # a recurrence is never the spec's equation verbatim: its own equations are not these
        if (d.name in sdefs and core.canon(d) == core.canon(sdefs[d.name])
                and ("S", d.name) not in solved and ("C", d.name) not in solved and d.name not in lockstep
                and all(n in shared or n in verbatim for n in core.reads_of(d.body))):
            verbatim.add(d.name)
    identical = [n for n in em.claimed if n in verbatim]
    todo = [n for n in em.claimed if n not in identical and n not in lockstep]

    out = ["# Generated by lemma.  The claim: the candidate computes what the spec computes.",
           "import Base", "import ./Prelude.bend as P", ""]
    out.append("# real tensors, as t(id, [i0, ..]):")
    out += [f"#   {k}n  {name}{list(spec.shape_of(name))}" for name, k in em.tid.items()]
    if em.xid:
        out.append("# index tensors, as ix(id, i0, i1):")
        out += [f"#   {k}n  {name}{list(spec.shape_of(name))}" for name, k in em.xid.items()]
    out.append("# constants, as c(id):   " + ",  ".join(f"{k}n = {v!r}" for v, k in em.cid.items()))
    out.append("# sizes, as n(id):       " + ",  ".join(f"{k}n = {v}" for v, k in em.sid.items()))
    out.append("# functions, as fn(id, x): " + ",  ".join(f"{k}n = {name}" for name, k in FN_CODE.items()))
    out.append("# io(0n, a, b) = a / b,  io(1n, a, b) = a % b")
    out.append("")
    out.append("# The spec's tensors that the candidate does not have (S_) and the laws' left sides.")
    for d in spec.defs:
        if d.name not in em.claimed or d.name in todo:
            out.append(em.define(d, "S"))
    out.append("# The candidate's temporaries (C_) and the laws' right sides. Where the candidate")
    out.append("# recomputes a tensor it claims, the right side reads that tensor (`fold`).")
    canonical = [core.canon(d) for d in cand.defs]
    folded = fold([d for d in canonical if d.name not in lockstep], em.claimed)
    for d in canonical:
        if d.name in em.temps or d.name in todo:
            out.append(em.define(Def(d.name, d.vars, d.shape, folded[d.name]), "C"))

    hyps = _hypotheses(em, em.spec)
    params = [a for a, _ in PRE] + [a for a, _ in hyps]

    # A closed form satisfies its recurrence: its row 0 is the base, and its row t + 1 is
    # the step over its row t. `glue` gets from these, by induction on the row, that the
    # recurrence is its closed form at every row.
    names: list[str] = []
    binders: dict[str, list[str]] = {}
    for (side, name), d in solved.items():
        c = core.canon(d)
        row, rest = c.vars[0], list(c.vars[1:])
        fn = f"{side}_{name}"

        def at(first, others, fn=fn):
            return f"{fn}({', '.join([PRE_ARGS, first, *others])})"

        for part, variables, left, body in (
                ("base", rest, at("0n", rest), core.subst(c.body.base, {row: IConst(0)})),
                ("step", [row] + rest, at("1n+" + row, rest), c.body.step)):
            law = f"rec{side}_{name}_{part}"
            em.prev = (lambda idx, _side, at=at, row=row: at(row, idx)) if part == "step" else None
            try:
                right = em.e(body, side)
            finally:
                em.prev = None
            out.append(f"law {law}:")
            out += [f"  for ~{a}: {ty}" for a, ty in PRE + hyps]
            out += [f"  for +{v}: Nat" for v in variables]
            out.append(f"  {{{left} == {right} : R}}")
            out.append("")
            names.append(law)
            binders[law] = variables

    # Two recurrences in lockstep: their bases are equal, and their steps are equal when
    # both read the same row before, which is the tensor's own row as both programs have it.
    for name, (mine, theirs) in lockstep.items():
        mine, theirs = core.canon(mine), core.canon(theirs)
        row, rest = mine.vars[0], list(mine.vars[1:])
        for part, variables in (("base", rest), ("step", [row] + rest)):
            law = f"eq_{name}_{part}"
            sides = []
            for side, d in (("S", mine), ("C", theirs)):
                body = core.subst(d.body.base, {row: IConst(0)}) if part == "base" else d.body.step
                em.prev = lambda idx, side_, name=name, row=row: em.read(name, [row] + idx, side_)
                try:
                    sides.append(em.e(body, side))
                finally:
                    em.prev = None
            out.append(f"law {law}:")
            out += [f"  for ~{a}: {ty}" for a, ty in PRE + hyps]
            out += [f"  for +{v}: Nat" for v in variables]
            out.append(f"  {{{sides[0]} == {sides[1]} : R}}")
            out.append("")
            names.append(law)
            binders[law] = variables

    vars: dict[str, list[str]] = {}
    bounds: dict[str, list[tuple[str, str]]] = {}
    read = set()
    for d in spec.defs + cand.defs:
        read |= set(core.reads_of(d.body))
    for body in folded.values():        # a claimed tensor the candidate recomputes is read there
        read |= set(core.reads_of(body))
    for name in todo:
        d = core.canon(sdefs[name])
        vars[name] = list(d.vars)
        if bounded and name in spec.outputs and name not in read:
            bounds[name] = em.inside(d.vars, d.shape)
        out.append(f"law eq_{name}:")
        out += [f"  for ~{a}: {ty}" for a, ty in PRE + hyps]
        out += [f"  for +{v}: Nat" for v in d.vars]
        out += [f"  for +{a}: {ty}" for a, ty in bounds.get(name, [])]
        args = ", ".join([PRE_ARGS] + list(d.vars))
        out.append(f"  {{S_{name}({args}) == C_{name}({args}) : R}}")
        out.append("")
    return Laws("\n".join(out) + "\n", names + [f"eq_{n}" for n in todo], identical, params, vars, PRE + hyps,
                proof_header=_CUTS_MARK if cuts else "", bounds=bounds, sizes=tuple(em.sid),
                flat=(spec, cand), solved=solved, binders=binders, lockstep=lockstep,
                renamed={new: old for old, new in pairs.items()})


# --------------------------------------------------------------------------
# The claim
# --------------------------------------------------------------------------
#
# Everything above states proof obligations: convenient intermediate
# equations, chosen by Python. None of it is trusted. What the gate asserts
# is below: the two programs, printed as `Kernel.bend` data, compute the same
# outputs under the meaning `Kernel.value` gives them. A proof is accepted
# only if Bend derives that statement from it.

FAMILY = "Nat -> +List<Nat> -> R"    # real tensors by number: inputs t(id, [indices]), definitions d(place, [indices])
MAX_LITERAL = 2 ** 31


@dataclass
class Claim:
    text: str                           # CLAIM.bend: the whole trusted statement for this pair
    names: list[str]                    # one law per output, same<k>
    hyps: list[tuple[str, str]]         # what the model may be assumed to satisfy
    place: dict[str, dict[str, int]]    # side -> tensor -> distance from the top of system()
    vars: dict[str, list[str]]          # law -> its index variables
    outputs: list[str]
    inside: dict[str, list[tuple[str, str]]] = field(default_factory=dict)   # law -> its premises after them


class _Reifier:
    """Print a program as Kernel.bend data. This is the trusted translation:
    one constructor per IR node, names resolved to positions, nothing else."""

    def __init__(self, em: _Emitter, program: Program, base: int):
        self.em, self.program, self.base = em, program, base
        self.kind = {i.name: i.kind for i in program.inputs}
        self.rank = {i.name: len(i.shape) for i in program.inputs}
        self.at: dict[str, int] = {}    # definitions seen so far -> absolute position

    def fail(self, d, why):
        raise Unsupported(f"{d.name}: {why}")

    def index(self, d, e, scope) -> str:
        if isinstance(e, IVar):
            if e.name not in scope:
                self.fail(d, f"index variable {e.name} is not bound")
            return f"K.IVar{{{_nat(scope.index(e.name))}}}"
        if isinstance(e, IConst):
            if type(e.value) is not int or not 0 <= e.value < MAX_LITERAL:
                self.fail(d, f"index literal {e.value!r} is not a natural number below 2^31")
            return "K.IZero{}" if e.value == 0 else f"K.ISize{{{_nat(self.em.sid[e.value])}}}"
        if isinstance(e, IBin):
            a, b = self.index(d, e.a, scope), self.index(d, e.b, scope)
            if e.op == "+":
                return f"K.IAdd{{{a}, {b}}}"
            if e.op == "*":
                return f"K.IMul{{{a}, {b}}}"
            if e.op in ("//", "%"):
                return f"K.IOp{{{'0n' if e.op == '//' else '1n'}, {a}, {b}}}"
            self.fail(d, f"unknown index operator {e.op!r}")
        if isinstance(e, IRead):
            if self.kind.get(e.tensor) != "index":
                self.fail(d, f"{e.tensor} is not an index input")
            return f"K.IRead{{{_nat(self.em.xid[e.tensor])}, {self.pair(d, e.tensor, e.idx, scope)}}}"
        self.fail(d, f"unknown index expression {type(e).__name__}")

    def pair(self, d, tensor, idx, scope) -> str:
        """The two indices an index input is read at; an axis it lacks is read at zero."""
        if len(idx) != self.rank[tensor]:
            self.fail(d, f"{tensor} has {self.rank[tensor]} axes, read with {len(idx)} indices")
        if len(idx) > 2:
            self.fail(d, f"{tensor} has {len(idx)} axes; an index input has at most 2")
        return ", ".join([self.index(d, i, scope) for i in idx] + ["K.IZero{}"] * (2 - len(idx)))

    def listed(self, d, tensor, idx, scope) -> str:
        """The indices a real tensor is read at: one for each of its axes, as a K.IList."""
        if len(idx) != self.rank[tensor]:
            self.fail(d, f"{tensor} has {self.rank[tensor]} axes, read with {len(idx)} indices")
        out = "K.INil{}"
        for i in reversed(idx):
            out = f"K.ICons{{{self.index(d, i, scope)}, {out}}}"
        return out

    def expr(self, d, x, scope, here, step=False) -> str:
        """`step`: x is in the step of the recurrence d. There place 0 is the row before of
        d itself, read by `Prev`, and a definition below is one place further than usual."""
        if isinstance(x, Const):
            if type(x.value) not in (int, float) or x.value != x.value or abs(x.value) == float("inf"):
                self.fail(d, f"constant {x.value!r} is not a finite real")
            return f"K.Const{{{_nat(self.em.cid[x.value])}}}"
        if isinstance(x, Read):
            if x.tensor in self.at:
                back = here - 1 - self.at[x.tensor] + (1 if step else 0)
                return f"K.Local{{{_nat(back)}, {self.listed(d, x.tensor, x.idx, scope)}}}"
            if self.kind.get(x.tensor) != "real":
                self.fail(d, f"{x.tensor} is not a real tensor defined before this point")
            return f"K.Input{{{_nat(self.em.tid[x.tensor])}, {self.listed(d, x.tensor, x.idx, scope)}}}"
        if isinstance(x, core.Prev):
            if not step:
                self.fail(d, "prev is read outside the step of a recurrence")
            if len(x.idx) != len(d.shape) - 1:
                self.fail(d, f"prev has {len(d.shape) - 1} axes, read with {len(x.idx)} indices")
            at = "K.INil{}"
            for i in reversed(x.idx):
                at = f"K.ICons{{{self.index(d, i, scope)}, {at}}}"
            return f"K.Local{{0n, {at}}}"
        if isinstance(x, (Add, Mul)):
            return (f"K.{type(x).__name__}{{{self.expr(d, x.a, scope, here, step)}, "
                    f"{self.expr(d, x.b, scope, here, step)}}}")
        if isinstance(x, Neg):
            return f"K.Neg{{{self.expr(d, x.a, scope, here, step)}}}"
        if isinstance(x, Fn):
            if x.name not in FN_CODE:
                self.fail(d, f"unknown function {x.name!r}")
            return f"K.Fn{{{_nat(FN_CODE[x.name])}, {self.expr(d, x.a, scope, here, step)}}}"
        if isinstance(x, core.Reduction) and type(x) in (Sum, core.Max):
            if isinstance(x.size, core.IExpr):
                # The first `size` terms: the size is read in the scope outside the reduction,
                # as K.Sum and K.Max read it, and with no terms the value is `init`.
                size = self.index(d, x.size, scope)
            else:
                least = 1 if isinstance(x, core.Max) else 0     # an empty maximum has no value
                if type(x.size) is not int or not least <= x.size < MAX_LITERAL:
                    self.fail(d, f"reduction over {x.size!r} elements")
                size = self.index(d, IConst(x.size), scope)
            return (f"K.{type(x).__name__}{{{size}, "
                    f"{self.expr(d, x.init, scope, here, step)}, {self.expr(d, x.body, [x.var] + scope, here, step)}}}")
        if isinstance(x, Select):
            return (f"K.Sel{{{self.index(d, x.i, scope)}, {self.index(d, x.j, scope)}, "
                    f"{self.expr(d, x.a, scope, here, step)}, {self.expr(d, x.b, scope, here, step)}}}")
        # a Scan among them: a recurrence is the whole body of its definition (`defs`)
        self.fail(d, f"{type(x).__name__} cannot be stated in the claim")

    def defs(self) -> list[str]:
        """Each definition as its Kernel.bend constructor, open for the definitions before
        it: `K.Def{body` or, for a recurrence, `K.Rec{base, step`."""
        out = []
        for k, d in enumerate(self.program.defs):
            if len(d.vars) != len(d.shape) or len(set(d.vars)) != len(d.vars):
                self.fail(d, "a definition needs one distinct index variable per axis")
            if d.name in self.at or d.name in self.kind:
                self.fail(d, "defined twice")
            here, scope = self.base + k, list(d.vars)
            if isinstance(d.body, core.Scan):
                # K.Rec: its first index variable is the row, 0 in the base and the row
                # before in the step, as in `core.Scan`.
                if not d.vars:
                    self.fail(d, "a recurrence has a row axis")
                out.append(f"K.Rec{{{self.expr(d, d.body.base, scope, here)}, "
                           f"{self.expr(d, d.body.step, scope, here, step=True)}")
            else:
                out.append(f"K.Def{{{self.expr(d, d.body, scope, here)}")
            self.at[d.name] = here
            self.rank[d.name] = len(d.shape)
        return out


def claim(spec: Program, cand: Program) -> Claim:
    """The statement the flat gate proves for this pair, and nothing less.

    system() holds the spec's definitions with the candidate's stacked on top,
    all reading the same inputs. For every output and every index inside it
    (each index below its axis: the `in_v` premises), the spec's tensor and the
    candidate's tensor have the same Kernel.value, in every model of the real
    numbers that satisfies the hypotheses. Past the end of an output the two
    may differ: a kernel that wraps or pads rows reads other elements there,
    and nothing reads an output there. It depends on the
    two programs only: not on the proof, the lemmas, or how the proof is found.
    """
    return _claim(*_proof_programs(spec, cand))


def _claim(spec, cand, below=()):
    """`below` asks for one more kind of model fact, used by gradient claims only
    (`gradproof`): for a pair (c, n) of this pair's own literals with c < n, the fact
    that index c is inside an axis of size n. It is checked here before it is stated."""
    em = _Emitter(spec, cand)
    for i in spec.inputs:
        if i.kind not in ("real", "index") or (i.kind == "index" and len(i.shape) > 2):
            raise Unsupported(f"input {i.name} cannot be stated in the claim")
    bodies = _Reifier(em, spec, 0).defs()
    second = _Reifier(em, cand, len(spec.defs))
    bodies += second.defs()
    total = len(bodies)
    place = {"S": {d.name: total - 1 - k for k, d in enumerate(spec.defs)},
             "C": {d.name: total - 1 - len(spec.defs) - k for k, d in enumerate(cand.defs)}}
    hyps = _hypotheses(em, spec)
    for small, size in sorted(set(below)):
        if type(small) is not int or type(size) is not int or not 0 < small < size or size not in em.sid:
            raise Unsupported(f"cannot state that {small!r} is below {size!r}")
        hyps.append((f"below_{small}_{size}",
                     f"{{Nat.is_lt(n({_nat(em.sid[small])}), n({_nat(em.sid[size])})) == True{{}} : Bool}}"))

    out = ["# Generated by lemma. This file is the claim. Nothing else is trusted about this pair.",
           "import Base", "import ./Kernel.bend as K", ""]
    out.append("# real inputs, as K.Input{id, ..}:    " +
               ",  ".join(f"{k}n = {i.name}{list(i.shape)}" for i in spec.inputs if i.kind == "real"
                          for k in [em.tid[i.name]]))
    if em.xid:
        out.append("# index inputs, as K.IRead{id, ..}:   " +
                   ",  ".join(f"{k}n = {name}" for name, k in em.xid.items()))
    out.append("# constants, as K.Const{id}:          " + ",  ".join(f"{k}n = {v!r}" for v, k in em.cid.items()))
    out.append("# sizes, as K.ISize{id}:              " + ",  ".join(f"{k}n = {v}" for v, k in em.sid.items()))
    out.append("# functions, as K.Fn{id, x}:          " + ",  ".join(f"{k}n = {name}" for name, k in FN_CODE.items()))
    out.append("")
    out.append("# The spec's definitions, then the candidate's on top. Newest first: K.Local{back, at}")
    out.append("# reads the definition `back` places below at the indices `at`, and")
    out.append("# K.value(.., system(), back, [indices]) reads from the top.")
    out.append("def system() -> K.Defs:")
    labels = [f"spec {d.name}" for d in spec.defs] + [f"candidate {d.name}" for d in cand.defs]
    for k in reversed(range(total)):
        out.append(f"  # {total - 1 - k}n: {labels[k]}")
        out.append(f"  {bodies[k]},")
    out.append("  K.End{}" + "}" * total)
    out.append("")

    names, vars, inside = [], {}, {}
    shapes = {d.name: d.shape for d in spec.defs}
    for k, name in enumerate(spec.outputs):
        if shapes[name] != cand.shape_of(name):
            raise Unsupported(f"{name} has shape {cand.shape_of(name)}, the spec says {shapes[name]}")
        vs = [f"v{j}" for j in range(len(shapes[name]))]
        idx = "[" + ", ".join(vs) + "]"
        law = f"same{k}"
        names.append(law)
        vars[law] = vs
        # Every output index is inside its axis: the outputs agree where they exist.
        inside[law] = em.inside(vs, shapes[name])
        out.append(f"# output {name}")
        out.append(f"law {law}:")
        out += [f"  for ~{a}: {ty}" for a, ty in PRE + hyps]
        out += [f"  for +{v}: Nat" for v in vs]
        out += [f"  for +{a}: {ty}" for a, ty in inside[law]]
        out.append(f"  {{K.value({PRE_ARGS}, system(), {_nat(place['S'][name])}, {idx}) == "
                   f"K.value({PRE_ARGS}, system(), {_nat(place['C'][name])}, {idx}) : R}}")
        out.append("")
    return Claim("\n".join(out), names, hyps, place, vars, list(spec.outputs), inside)


def skeleton(l: Laws) -> str:
    """A PROOF.bend with every law left open."""
    out = ["import Base", "import ./Prelude.bend as P", "import ./Lemmas.bend as Lem", "import ./LAWS.bend as L", ""]
    for name in l.names:
        vs = l.binders[name] if name in l.binders else l.vars[name[3:]] + [a for a, _ in l.bounds.get(name[3:], [])]
        out.append(f"def L.{name}({', '.join(l.params + vs)}):")
        out.append("  ?TODO")
        out.append("")
    return l.proof_header + "\n".join(out)


# --------------------------------------------------------------------------
# The gate
# --------------------------------------------------------------------------


@dataclass
class Result:
    ok: bool
    reason: str
    laws: list[str] = field(default_factory=list)
    identical: list[str] = field(default_factory=list)
    output: str = ""
    certificate: str | None = None  # accepted, automatically generated proof
    obligations: Laws | None = field(default=None, repr=False)  # the intermediate equations proved
    claim: str | None = field(default=None, repr=False)  # CLAIM.bend Bend derived: the two programs' own values agree
    auxiliary_files: dict[str, str] = field(default_factory=dict, repr=False)


def bend_binary() -> str | None:
    return os.environ.get("LEMMA_BEND") or shutil.which("bend") or (
        os.path.expanduser("~/.bend/bin/bend") if os.path.exists(os.path.expanduser("~/.bend/bin/bend")) else None)


def _verdict_env() -> dict[str, str] | None:
    """Ensure `~/.elan/bin` is on PATH when `lean` is installed there so `bend --verdict`
    finds Lean v4.34.0 even from non-login shells."""
    if os.environ.get("BENDTT") or shutil.which("lean"):
        return None
    elan_bin = os.path.expanduser("~/.elan/bin")
    if os.path.exists(os.path.join(elan_bin, "lean")):
        env = dict(os.environ)
        env["PATH"] = elan_bin + os.pathsep + env.get("PATH", "")
        return env
    return None


def _verdict_flag() -> str:
    """`check_generated` requires `bend --verdict` (BendTT's Lean-verified kernel).
    An explicit `LEMMA_BEND_ALLOW_CHECK_ONLY=1` downgrade is ignored under `LEMMA_STRICT=1`."""
    if os.environ.get("LEMMA_STRICT") != "1" and os.environ.get("LEMMA_BEND_ALLOW_CHECK_ONLY") == "1":
        return "--check-only"
    return "--verdict"


def check_generated(filename, source, dependencies, bend, timeout):
    """Check a regenerated structural certificate with its exact library sources."""
    return _check_generated_cached(filename, source, dependencies, bend, timeout, _verdict_flag())


@lru_cache(maxsize=64)
def _check_generated_cached(filename, source, dependencies, bend, timeout, flag):
    if not bend:
        return False, "Bend is not installed"
    try:
        with tempfile.TemporaryDirectory(prefix="lemma-proof-") as directory:
            path = Path(directory)
            (path / filename).write_text(source)
            for name, contents in dependencies:
                (path / name).write_text(contents)
            env = _verdict_env() if flag == "--verdict" else None
            result = subprocess.run([bend, filename, flag], cwd=path, capture_output=True,
                                    text=True, timeout=timeout, env=env)
    except (OSError, subprocess.TimeoutExpired) as e:
        return False, str(e)
    log = (result.stdout + result.stderr).strip()
    return result.returncode == 0 and "ALL PROOFS CHECK" in log and "SOME PROOFS FAIL" not in log, log


_LAWS_IMPORTS = {"import Base", "import ./Prelude.bend as P", "import ./Lemmas.bend as Lem"}
_ALLOWED_IMPORTS = {"import Base", "import ./Prelude.bend as P", "import ./Lemmas.bend as Lem", "import ./LAWS.bend as L"}
_GLUE_IMPORTS = {
    "import Base", "import ./Prelude.bend as P", "import ./Kernel.bend as K",
    "import ./Lemmas.bend as Lem", "import ./LAWS.bend as L",
    "import ./PROOF.bend as Pf", "import ./CLAIM.bend as C",
}
_FORBIDDEN_BEND = re.compile(r"\b(trust|admit|axiom|postulate)\b")


def screen(proof: str, allowed=None, needs: str | None = "import ./LAWS.bend as L") -> str | None:
    """Refuse a Bend file that could pass without proving: open goals,
    unchecked recursion, axioms, foreign code, or unexpected imports."""
    allowed = _ALLOWED_IMPORTS if allowed is None else allowed
    code = "\n".join(line.split("#", 1)[0] for line in proof.splitlines())
    if "?" in code:
        return "the proof has open goals or unchecked defs (`?`)"
    if "@unsafe" in code:
        return "the proof uses @unsafe"
    if '"' in code or "'" in code:
        return "the proof contains string or foreign-import syntax"
    if re.search(r"\bdef\s+[Mm]ain\b", code) or re.search(r"\bdo\s", code) or re.search(r"\bIO\b", code):
        return "the proof defines a main or uses IO; a proof only proves"
    m = _FORBIDDEN_BEND.search(code)
    if m:
        return f"the proof uses forbidden keyword `{m.group(1)}`"
    for line in code.splitlines():
        s = " ".join(line.split())
        if s.startswith("import") and s not in allowed:
            return f"the proof may not `{s}`"
        if re.match(r"\s*(law|type)\b", line):
            pass   # helper laws and types are fine: they are checked like everything else
    if needs is not None and needs not in {" ".join(l.split()) for l in code.splitlines()}:
        return f"the proof does not {needs}"
    return None


_CUTS_MARK = "# lemma: intermediate proof steps\n"


def _symbolic(spec, cand, obligations, cuts, lemmas, timeout):
    from . import autoprove

    try:
        generated = autoprove.synthesize(spec, cand, obligations, cuts=cuts)
    except (Unsupported, RecursionError) as e:
        return Result(False, str(e), obligations.names, obligations.identical, obligations=obligations)
    generated = obligations.proof_header + generated
    result = _checked(obligations, generated, lemmas, timeout, (spec, cand), cuts)
    if result.ok:
        result.certificate = generated
    elif result.reason == "bend rejected the proof":
        location = re.search(r"^Location: L\.(\w+)\s*$", result.output, re.M)
        if location and location[1] in result.laws:
            result.reason += f" of {location[1]}"
    return result


def _overlay_laws_obj(data: dict) -> Laws | None:
    if not isinstance(data.get("laws_text"), str):
        return None
    raw_bounds = data.get("bounds") or {}
    bounds = {k: [(a, b) for a, b in v] for k, v in raw_bounds.items()}
    return Laws(
        text=data["laws_text"],
        names=list(data.get("names") or []),
        identical=list(data.get("identical") or []),
        params=list(data.get("params") or []),
        vars={k: list(v) for k, v in (data.get("vars") or {}).items()},
        proof_header=str(data.get("proof_header") or ""),
        bounds=bounds,
        binders={k: list(v) for k, v in (data.get("binders") or {}).items()},
    )


def _symbolic_overlay(overlay, spec, cand, cuts, lemmas, timeout, *, proof=None, bounded=True) -> Result:
    """Run Tier 1 overlay Python in an isolated child process and check the returned
    Bend files against the parent's own trusted CLAIM.bend."""
    data = prover_overlay.run_flat_prover(
        overlay, spec, cand, cuts=cuts, timeout=timeout, proof=proof, bounded=bounded
    )
    l = _overlay_laws_obj(data)
    if not data.get("ok") or l is None:
        return Result(
            False,
            str(data.get("reason") or "overlay prover failed"),
            l.names if l else [],
            l.identical if l else [],
            obligations=l,
        )
    proof_text = str(data.get("proof_text") or "")
    glue_text = str(data.get("glue_text") or "")
    result = _checked(l, proof_text, lemmas, timeout, (spec, cand), cuts, glue_text=glue_text)
    if result.ok and l.names:
        result.certificate = proof_text
    elif result.reason == "bend rejected the proof":
        location = re.search(r"^Location: L\.(\w+)\s*$", result.output, re.M)
        if location and location[1] in result.laws:
            result.reason += f" of {location[1]}"
    return result


def _finite(l, proof, lemmas, timeout):
    """The fixed-shape route. Python evaluates both programs to one expression
    DAG and Bend checks equations between its nodes, so the claim is not
    derived: `Result.claim` stays None and LEMMA_STRICT refuses the accept."""
    if not l.names:
        return Result(False, "no output elements to compare", [], [])
    return _checked(l, proof, lemmas, timeout)


def check(spec: Program | control.Program | control.Graph,
          cand: Program | control.Program | control.Graph,
          proof: str | None = None, lemmas: str | None = None,
          timeout: float = 600, *, invariant=None) -> Result:
    """Prove output equivalence, or replay a certificate against regenerated laws.

    `Result.claim` is set when Bend derived the pair's own claim: `claim` for
    flat programs (the accept then rests on Kernel.bend, the printer in
    `_Reifier` and Bend), `loop_claim.claim` for two row loops (Loop.bend, the
    printer in `loop_claim` and Bend).
    Other accepts rest on Python having translated the programs faithfully
    into what Bend checked. LEMMA_STRICT=1 refuses those.
    """
    return strict(_check(spec, cand, proof, lemmas, timeout, invariant))


def strict(result: Result) -> Result:
    """Under LEMMA_STRICT=1, an accept that did not derive a claim is a refusal."""
    if result.ok and result.claim is None and os.environ.get("LEMMA_STRICT", "0") not in ("", "0"):
        return Result(False, f"LEMMA_STRICT: accepted only through a translated claim ({result.reason})",
                      result.laws, result.identical, result.output, obligations=result.obligations)
    return result


def _replay_flat(spec, cand, proof, lemmas, timeout, public, has_cuts):
    """Check a saved proof against its obligations. Every route derives the current claim."""
    cuts_modes = (False, True) if has_cuts else (False,)
    if proof.startswith(_CUTS_MARK):
        cuts_modes = (True,)
    deadline = time.monotonic() + timeout
    first = None
    for bounded in (True, False):
        for cuts in cuts_modes:
            laws = public if bounded and not cuts else _laws(spec, cand, cuts=cuts, bounded=bounded)
            remaining = max(0.0, deadline - time.monotonic())
            verdict = _checked(laws, proof, lemmas, remaining, (spec, cand), cuts)
            if verdict.ok or verdict.reason == "bend timed out":
                return verdict
            if first is None:
                first = verdict
                if first.reason != "bend rejected the proof":
                    return first
    return first


def _check(spec, cand, proof, lemmas, timeout, invariant) -> Result:
    from . import control_proof, pointwise

    if invariant is not None:
        from . import relational
        if lemmas is not None:
            return Result(False, "custom scalar lemmas require flat IR")
        return relational.check(spec, cand, invariant, proof=proof, timeout=timeout)

    structured = (control.Program, control.Graph)
    if isinstance(spec, structured) or isinstance(cand, structured):
        if not isinstance(spec, structured) or not isinstance(cand, structured):
            return Result(False, "control flow requires two structured programs")
        if lemmas is not None:
            return Result(False, "custom scalar lemmas require flat IR")
        return control_proof.check(spec, cand, proof, timeout)

    try:
        spec, cand = _proof_programs(spec, cand)
        private = {d.name for d in spec.defs} - set(spec.outputs)
        has_cuts = any(d.name in private for d in cand.defs)
        overlay = prover_overlay.prover_dir()
        if overlay is not None:
            _claim(spec, cand)  # validate trusted claim in parent before invoking overlay
            deadline = time.monotonic() + timeout

            def remaining():
                return max(0.0, deadline - time.monotonic())

            if proof is not None:
                if proof.startswith(pointwise.MARK):
                    return _finite(pointwise.Problem(spec, cand).laws, proof, lemmas, timeout)
                cuts_modes = (True,) if proof.startswith(_CUTS_MARK) else ((False, True) if has_cuts else (False,))
                first = None
                for bounded in (True, False):
                    for cuts in cuts_modes:
                        verdict = _symbolic_overlay(
                            overlay, spec, cand, cuts, lemmas, remaining(), proof=proof, bounded=bounded
                        )
                        if verdict.ok or verdict.reason == "bend timed out":
                            return verdict
                        if first is None:
                            first = verdict
                            if first.reason != "bend rejected the proof":
                                return first
                return first
            result = _symbolic_overlay(overlay, spec, cand, False, lemmas, remaining())
            if result.ok or result.reason in ("bend is not installed", "bend timed out"):
                return result
            if has_cuts:
                modular = _symbolic_overlay(overlay, spec, cand, True, lemmas, remaining())
                if modular.ok:
                    return modular
            return result

        public = _laws(spec, cand)
        if proof is not None:
            if proof.startswith(pointwise.MARK):
                return _finite(pointwise.Problem(spec, cand).laws, proof, lemmas, timeout)
            return _replay_flat(spec, cand, proof, lemmas, timeout, public, has_cuts)
        if not public.names:
            return _checked(public, "", lemmas, timeout, (spec, cand))

        deadline = time.monotonic() + timeout

        def remaining():
            return max(0.0, deadline - time.monotonic())

        result = _symbolic(spec, cand, public, False, lemmas, remaining())
        if result.ok or result.reason in ("bend is not installed", "bend timed out"):
            return result
        if has_cuts:
            # Optional helper claims can split a large proof. A failed
            # correspondence never becomes a reason to reject the candidate.
            modular = _symbolic(spec, cand, _laws(spec, cand, cuts=True), True, lemmas, remaining())
            if modular.ok:
                return modular
        if any(isinstance(d.body, core.Scan) for d in spec.defs + cand.defs):
            return result               # the fixed-shape route has no reading of a recurrence
        try:
            finite = pointwise.Problem(spec, cand)
            generated = finite.certificate()
        except (Unsupported, RecursionError) as e:
            result.output = (result.output + "\n" + str(e)).strip()
            return result
        checked = _finite(finite.laws, generated, lemmas, remaining())
        if checked.ok:
            checked.certificate = generated
        return checked
    except (Unsupported, RecursionError) as e:
        return Result(False, f"unsupported: {e}")


ROW_MARK = "# lemma: row-loop derivation\n"
_ROW_IMPORTS = {"import Base", "import ./Loop.bend as L", "import ./LoopLemmas.bend as LL", "import ./CLAIM.bend as C"}
_ROW_LIBRARIES = ("Loop.bend", "LoopLemmas.bend")


def row_loops(spec, cand, hints, proof: str | None = None, timeout: float = 600) -> Result | None:
    """The structured gate that derives a claim, for two row loops.

    `loop_claim.claim(spec, cand)` prints the two programs as Loop.bend data
    and states that they return the same rows for every input length. The
    accept is Bend's: it must derive that statement from the proof, which
    `loop_glue` writes from the proposal's hints or the caller replays.
    Returns None when the pair is outside the fragment or no derivation is
    found, so that the caller can fall back; a replayed derivation that Bend
    rejects is a refusal.
    """
    from . import loop_claim, loop_glue, source

    replay = proof is not None
    if replay and not proof.startswith(ROW_MARK):
        return None
    try:
        stated = loop_claim.claim(spec, cand)
    except source.Unsupported as e:
        return Result(False, f"unsupported: {e}") if replay else None
    if not replay:
        overlay = prover_overlay.prover_dir()
        if overlay is not None:
            data = prover_overlay.run_row_loop_prover(overlay, stated, hints, timeout=timeout)
            if not data.get("ok"):
                return None
            proof = str(data.get("glue_text") or "")
        else:
            try:
                proof = ROW_MARK + loop_glue.derive(stated, hints)
            except (source.Unsupported, RecursionError, KeyError, TypeError, AttributeError, AssertionError):
                return None
    bad = screen(proof, _ROW_IMPORTS, "import ./CLAIM.bend as C")
    if bad or bend_binary() is None:
        return Result(False, bad or "bend is not installed") if replay else None
    files = {"CLAIM.bend": stated.text, "GLUE.bend": proof}
    for name in _ROW_LIBRARIES:
        try:
            lib_path = prover_overlay.bend_library_path(name)
        except ValueError as e:
            return Result(False, str(e), [stated.law])
        with open(lib_path) as f:
            files[name] = f.read()
    with tempfile.TemporaryDirectory(prefix="lemma-") as tmp:
        for name, text in files.items():
            with open(os.path.join(tmp, name), "w") as f:
                f.write(text)
        try:
            ok, text = _bend(tmp, "GLUE.bend", timeout)
        except subprocess.TimeoutExpired:
            return Result(False, "bend timed out") if replay else None
        except OSError as e:
            return Result(False, f"could not run Bend: {e}") if replay else None
    if not ok:
        return Result(False, "bend rejected the derivation of the claim", [stated.law], output=text) if replay else None
    del files["GLUE.bend"]
    return Result(True, "row-loop induction", [stated.law], output=text, certificate=proof, claim=stated.text,
                  auxiliary_files=files)


def _bend(tmp, entry, timeout):
    r = subprocess.run([bend_binary(), entry, "--check-only"], cwd=tmp, capture_output=True, text=True, timeout=timeout)
    text = (r.stdout + r.stderr).strip()
    return r.returncode == 0 and "ALL PROOFS CHECK" in r.stdout and "SOME PROOFS FAIL" not in text, text


_STUB = "import Base\nimport ./LAWS.bend as L\n"


def _checked(l: Laws, proof: str, lemmas, timeout, pair=None, cuts=False, *, glue_text: str | None = None) -> Result:
    """Accept only on Bend's word.

    With `pair`, the two programs: Bend must derive their claim (`claim`) from
    the proof. The laws `l` are then only stepping stones, and the reasoning
    that picked them (verbatim equations, cut points, dead code) is checked,
    not trusted. Without `pair`, Bend checks the laws alone and the caller
    answers for what they mean.
    """
    stated = _claim(*pair) if pair else None
    if glue_text is not None:
        bad_laws = screen(l.text, _LAWS_IMPORTS, needs=None)
        if bad_laws:
            return Result(False, f"LAWS.bend rejected: {bad_laws}", l.names, l.identical, obligations=l)
    if l.names:
        if not proof.strip():
            return Result(False, f"no PROOF.bend ({len(l.names)} laws to prove)", l.names, l.identical, obligations=l)
        bad = screen(proof)
        if bad:
            return Result(False, bad, l.names, l.identical, obligations=l)
        defined = set(re.findall(r"^def L\.(\w+)\(", proof, re.M))
        missing = [n for n in l.names if n not in defined]
        if missing:
            return Result(False, f"no proof of {', '.join(missing)}", l.names, l.identical, obligations=l)
    elif not pair:
        return Result(False, "nothing to check", [], l.identical)
    files = {"LAWS.bend": l.text, "PROOF.bend": proof if l.names else _STUB}
    entry = "PROOF.bend"
    if pair:
        if glue_text is None:
            from . import glue
            derived = glue.flat(*pair, l, stated, cuts=cuts)
        else:
            derived = glue_text
        files["CLAIM.bend"] = stated.text
        files["GLUE.bend"] = derived
        entry = "GLUE.bend"
        # Bend checks the entry file and what it imports. The derivation is not trusted, so
        # screen it and verify that it imports the claim and proves each of its laws: a law
        # of CLAIM.bend with no definition in the entry would not be checked at all.
        if not re.search(r"^import \./CLAIM\.bend as C$", derived, re.M):
            return Result(False, "the derivation does not import the claim", l.names, l.identical, obligations=l)
        bad_glue = screen(derived, _GLUE_IMPORTS, needs="import ./CLAIM.bend as C")
        if bad_glue:
            return Result(False, f"GLUE.bend rejected: {bad_glue}", l.names, l.identical, obligations=l)
        proved = set(re.findall(r"^def C\.(\w+)\(", derived, re.M))
        if not stated.names or any(law not in proved for law in stated.names):
            return Result(False, "the derivation does not prove every law of the claim", l.names, l.identical, obligations=l)
    if bend_binary() is None:
        return Result(False, "bend is not installed", l.names, l.identical)
    if lemmas is None:
        try:
            lemmas_path = prover_overlay.bend_library_path("Lemmas.bend")
        except ValueError as e:
            return Result(False, str(e), l.names, l.identical, obligations=l)
    else:
        lemmas_path = None
    with tempfile.TemporaryDirectory(prefix="lemma-") as tmp:
        for name in ("Prelude.bend", "Kernel.bend"):
            shutil.copy(os.path.join(HERE, "bend", name), tmp)
        if lemmas is None:
            shutil.copy(lemmas_path, os.path.join(tmp, "Lemmas.bend"))
        else:
            files["Lemmas.bend"] = lemmas
        for name, text in files.items():
            with open(os.path.join(tmp, name), "w") as f:
                f.write(text)
        try:
            # --check-only: check the file and its imports, run nothing
            ok, text = _bend(tmp, entry, timeout)
            if not ok and pair and l.names:
                # Say which half failed: the proof of the laws, or the step from the laws to the claim.
                proved, detail = _bend(tmp, "PROOF.bend", timeout)
                if not proved:
                    return Result(False, "bend rejected the proof", l.names, l.identical, detail, obligations=l)
        except subprocess.TimeoutExpired:
            return Result(False, "bend timed out", l.names, l.identical)
        except OSError as e:
            return Result(False, f"could not run Bend: {e}", l.names, l.identical)
    if not ok:
        reason = "bend rejected the derivation of the claim" if pair else "bend rejected the proof"
        return Result(False, reason, l.names, l.identical, text, obligations=l)
    reason = "ALL PROOFS CHECK" if l.names else "every output is the spec's equation verbatim"
    return Result(True, reason, l.names, l.identical, text, obligations=l, claim=stated.text if pair else None)
