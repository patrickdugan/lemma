# Lemmas about sums over an abstract commutative ring.  Not trusted: every
# one of these is checked by Bend like any other proof.
import Base
import ./Prelude.bend as P

law zero_add:
  for ~R: Data
  for ~add: R -> R -> R
  for ~zero: R
  for ~comm: @x: R -> @y: R -> {add(x, y) == add(y, x) : R}
  for ~unit: @x: R -> {add(x, zero) == x : R}
  for +x: R
  {add(zero, x) == x : R}

def zero_add(R, add, zero, comm, unit, x):
  Equal.trans(R, add(zero, x), add(x, zero), x, comm(zero, x), unit(x))

law mul_zero:
  for ~R: Data
  for ~add: R -> R -> R
  for ~mul: R -> R -> R
  for ~neg: R -> R
  for ~zero: R
  for ~assoc: @x: R -> @y: R -> @z: R -> {add(add(x, y), z) == add(x, add(y, z)) : R}
  for ~unit: @x: R -> {add(x, zero) == x : R}
  for ~inv: @x: R -> {add(x, neg(x)) == zero : R}
  for ~dist: @x: R -> @y: R -> @z: R -> {mul(x, add(y, z)) == add(mul(x, y), mul(x, z)) : R}
  for +x: R
  {mul(x, zero) == zero : R}

def mul_zero(R, add, mul, neg, zero, assoc, unit, inv, dist, x):
  +a = mul(x, zero)
  %inv(a) : {a == _ : R}
  %unit(zero) : {a == add(mul(x, _), neg(a)) : R}
  %Equal.sym(R, mul(x, add(zero, zero)), add(a, a), dist(x, zero, zero)) : {a == add(_, neg(a)) : R}
  %Equal.sym(R, add(add(a, a), neg(a)), add(a, add(a, neg(a))), assoc(a, a, neg(a))) : {a == _ : R}
  %Equal.sym(R, add(a, neg(a)), zero, inv(a)) : {a == add(a, _) : R}
  Equal.sym(R, add(a, zero), a, unit(a))

law zero_mul:
  for ~R: Data
  for ~add: R -> R -> R
  for ~mul: R -> R -> R
  for ~neg: R -> R
  for ~zero: R
  for ~assoc: @x: R -> @y: R -> @z: R -> {add(add(x, y), z) == add(x, add(y, z)) : R}
  for ~unit: @x: R -> {add(x, zero) == x : R}
  for ~inv: @x: R -> {add(x, neg(x)) == zero : R}
  for ~dist: @x: R -> @y: R -> @z: R -> {mul(x, add(y, z)) == add(mul(x, y), mul(x, z)) : R}
  for ~comm: @x: R -> @y: R -> {mul(x, y) == mul(y, x) : R}
  for +x: R
  {mul(zero, x) == zero : R}

def zero_mul(R, add, mul, neg, zero, assoc, unit, inv, dist, comm, x):
  Equal.trans(R, mul(zero, x), mul(x, zero), zero, comm(zero, x),
    mul_zero(~R, ~add, ~mul, ~neg, ~zero, ~assoc, ~unit, ~inv, ~dist, x))

# Multiplying by an additive inverse commutes with taking the inverse.
law mul_neg:
  for ~R: Data
  for ~add: R -> R -> R
  for ~mul: R -> R -> R
  for ~neg: R -> R
  for ~zero: R
  for ~add_assoc: @x: R -> @y: R -> @z: R -> {add(add(x, y), z) == add(x, add(y, z)) : R}
  for ~add_comm: @x: R -> @y: R -> {add(x, y) == add(y, x) : R}
  for ~add_zero: @x: R -> {add(x, zero) == x : R}
  for ~add_neg: @x: R -> {add(x, neg(x)) == zero : R}
  for ~distrib: @x: R -> @y: R -> @z: R -> {mul(x, add(y, z)) == add(mul(x, y), mul(x, z)) : R}
  for +x: R
  for +y: R
  {mul(x, neg(y)) == neg(mul(x, y)) : R}

def mul_neg(R, add, mul, neg, zero, add_assoc, add_comm, add_zero, add_neg, distrib, x, y):
  +xy = mul(x, y)
  +nxy = neg(xy)
  +xn = mul(x, neg(y))
  %add_zero(nxy) : {xn == _ : R}
  %add_comm(zero, nxy) : {xn == _ : R}
  %mul_zero(~R, ~add, ~mul, ~neg, ~zero, ~add_assoc, ~add_zero, ~add_neg, ~distrib, x) : {xn == add(_, nxy) : R}
  %add_neg(y) : {xn == add(mul(x, _), nxy) : R}
  %Equal.sym(R, mul(x, add(y, neg(y))), add(xy, xn), distrib(x, y, neg(y))) : {xn == add(_, nxy) : R}
  %add_comm(xn, xy) : {xn == add(_, nxy) : R}
  %Equal.sym(R, add(add(xn, xy), nxy), add(xn, add(xy, nxy)), add_assoc(xn, xy, nxy)) : {xn == _ : R}
  %Equal.sym(R, add(xy, nxy), zero, add_neg(xy)) : {xn == add(xn, _) : R}
  %Equal.sym(R, add(xn, zero), xn, add_zero(xn)) : {xn == _ : R}
  {==}

# Move an initial accumulator outside a sum, by induction on its length.
law sum_init:
  for ~R: Data
  for ~add: R -> R -> R
  for ~zero: R
  for ~assoc: @x: R -> @y: R -> @z: R -> {add(add(x, y), z) == add(x, add(y, z)) : R}
  for ~comm: @x: R -> @y: R -> {add(x, y) == add(y, x) : R}
  for ~unit: @x: R -> {add(x, zero) == x : R}
  for ~f: @+i: Nat -> R
  for +m: Nat
  for +z: R
  {P.sum(~R, ~add, ~z, ~f, m) == add(P.sum(~R, ~add, ~zero, ~f, m), z) : R}

def sum_init(R, add, zero, assoc, comm, unit, f, m, z):
  match m:
    case 0n:
      Equal.sym(R, add(zero, z), z, zero_add(~R, ~add, ~zero, ~comm, ~unit, z))
    case 1n+p:
      +s = P.sum(~R, ~add, ~zero, ~f, p)
      +a = f(p)
      %Equal.sym(R, P.sum(~R, ~add, ~z, ~f, p), add(s, z), sum_init(~R, ~add, ~zero, ~assoc, ~comm, ~unit, ~f, p, z)) : {add(_, a) == add(add(s, a), z) : R}
      %Equal.sym(R, add(add(s, z), a), add(s, add(z, a)), assoc(s, z, a)) : {_ == add(add(s, a), z) : R}
      %comm(a, z) : {add(s, _) == add(add(s, a), z) : R}
      Equal.sym(R, add(add(s, a), z), add(s, add(a, z)), assoc(s, a, z))

law lt_zero:
  for +y: Nat
  {Nat.is_lt(y, 0n) == False{} : Bool}

def lt_zero(y):
  match y:
    case 0n:
      {==}
    case 1n+p:
      {==}

# The summand has value g(True{}) at one index, and g(False{}) = zero elsewhere.
law select_step:
  for ~R: Data
  for ~add: R -> R -> R
  for ~zero: R
  for ~comm: @x: R -> @y: R -> {add(x, y) == add(y, x) : R}
  for ~unit: @x: R -> {add(x, zero) == x : R}
  for ~g: Bool -> R
  for ~miss: {g(False{}) == zero : R}
  for +y: Nat
  for +p: Nat
  {add(P.sel(~R, Nat.is_lt(y, p), g(True{}), zero), g(Nat.is_eq(y, p))) == P.sel(~R, Nat.is_lt(y, 1n+p), g(True{}), zero) : R}

def select_step(R, add, zero, comm, unit, g, miss, y, p):
  match y p:
    case 0n 0n:
      zero_add(~R, ~add, ~zero, ~comm, ~unit, g(True{}))
    case 0n 1n+pp:
      %Equal.sym(R, g(False{}), zero, miss) : {add(g(True{}), _) == g(True{}) : R}
      unit(g(True{}))
    case 1n+yp 0n:
      %Equal.sym(Bool, Nat.is_lt(yp, 0n), False{}, lt_zero(yp)) : {add(zero, g(False{})) == P.sel(~R, _, g(True{}), zero) : R}
      %Equal.sym(R, g(False{}), zero, miss) : {add(zero, _) == zero : R}
      unit(zero)
    case 1n+yp 1n+pp:
      select_step(~R, ~add, ~zero, ~comm, ~unit, ~g, ~miss, yp, pp)

law sum_select:
  for ~R: Data
  for ~add: R -> R -> R
  for ~zero: R
  for ~comm: @x: R -> @y: R -> {add(x, y) == add(y, x) : R}
  for ~unit: @x: R -> {add(x, zero) == x : R}
  for ~g: Bool -> R
  for ~miss: {g(False{}) == zero : R}
  for +m: Nat
  for +y: Nat
  {P.sum(~R, ~add, ~zero, ~(+j => g(Nat.is_eq(y, j))), m) == P.sel(~R, Nat.is_lt(y, m), g(True{}), zero) : R}

def sum_select(R, add, zero, comm, unit, g, miss, m, y):
  match m:
    case 0n:
      %Equal.sym(Bool, Nat.is_lt(y, 0n), False{}, lt_zero(y)) : {zero == P.sel(~R, _, g(True{}), zero) : R}
      {==}
    case 1n+p:
      +s = P.sum(~R, ~add, ~zero, ~(+j => g(Nat.is_eq(y, j))), p)
      +hit = P.sel(~R, Nat.is_lt(y, p), g(True{}), zero)
      %Equal.sym(R, s, hit, sum_select(~R, ~add, ~zero, ~comm, ~unit, ~g, ~miss, p, y)) : {add(_, g(Nat.is_eq(y, p))) == P.sel(~R, Nat.is_lt(y, 1n+p), g(True{}), zero) : R}
      select_step(~R, ~add, ~zero, ~comm, ~unit, ~g, ~miss, y, p)

law bounded_sum_select:
  for ~R: Data
  for ~add: R -> R -> R
  for ~zero: R
  for ~comm: @x: R -> @y: R -> {add(x, y) == add(y, x) : R}
  for ~unit: @x: R -> {add(x, zero) == x : R}
  for ~g: Bool -> R
  for ~miss: {g(False{}) == zero : R}
  for +m: Nat
  for +y: Nat
  for bound: {Nat.is_lt(y, m) == True{} : Bool}
  {P.sum(~R, ~add, ~zero, ~(+j => g(Nat.is_eq(y, j))), m) == g(True{}) : R}

def bounded_sum_select(R, add, zero, comm, unit, g, miss, m, y, bound):
  +s = P.sum(~R, ~add, ~zero, ~(+j => g(Nat.is_eq(y, j))), m)
  %bound : {s == P.sel(~R, _, g(True{}), zero) : R}
  sum_select(~R, ~add, ~zero, ~comm, ~unit, ~g, ~miss, m, y)

# A pointwise equality lifts through a fold with any combining operation.
law sum_cong:
  for ~R: Data
  for ~combine: R -> R -> R
  for ~init: R
  for ~f: @+i: Nat -> R
  for ~g: @+i: Nat -> R
  for ~pointwise: @+i: Nat -> {f(i) == g(i) : R}
  for +n: Nat
  {P.sum(~R, ~combine, ~init, ~f, n) == P.sum(~R, ~combine, ~init, ~g, n) : R}

def sum_cong(R, combine, init, f, g, pointwise, n):
  match n:
    case 0n:
      {==}
    case 1n+p:
      +s = P.sum(~R, ~combine, ~init, ~f, p)
      %sum_cong(~R, ~combine, ~init, ~f, ~g, ~pointwise, p) : {combine(s, f(p)) == combine(_, g(p)) : R}
      Equal.cong(R, R, x => combine(s, x), f(p), g(p), pointwise(p))


law index_eq_comm:
  for +x: Nat
  for +y: Nat
  {Nat.is_eq(x, y) == Nat.is_eq(y, x) : Bool}

def index_eq_comm(x, y):
  match x y:
    case 0n 0n:
      {==}
    case 0n 1n+p:
      {==}
    case 1n+p 0n:
      {==}
    case 1n+p 1n+q:
      index_eq_comm(p, q)

law bounded_sum_select_rev:
  for ~R: Data
  for ~add: R -> R -> R
  for ~zero: R
  for ~comm: @x: R -> @y: R -> {add(x, y) == add(y, x) : R}
  for ~unit: @x: R -> {add(x, zero) == x : R}
  for ~g: Bool -> R
  for ~miss: {g(False{}) == zero : R}
  for +m: Nat
  for +y: Nat
  for bound: {Nat.is_lt(y, m) == True{} : Bool}
  {P.sum(~R, ~add, ~zero, ~(+j => g(Nat.is_eq(j, y))), m) == g(True{}) : R}

def bounded_sum_select_rev(R, add, zero, comm, unit, g, miss, m, y, bound):
  +a = P.sum(~R, ~add, ~zero, ~(+j => g(Nat.is_eq(j, y))), m)
  +b = P.sum(~R, ~add, ~zero, ~(+j => g(Nat.is_eq(y, j))), m)
  ab = sum_cong(~R, ~add, ~zero, ~(+j => g(Nat.is_eq(j, y))), ~(+j => g(Nat.is_eq(y, j))),
    ~(+j => Equal.cong(Bool, R, g, Nat.is_eq(j, y), Nat.is_eq(y, j), index_eq_comm(j, y))), m)
  Equal.trans(R, a, b, g(True{}), ab, bounded_sum_select(~R, ~add, ~zero, ~comm, ~unit, ~g, ~miss, m, y, bound))

# A fold depends only on its start value and its terms.
law sum_ext:
  for ~R: Data
  for ~combine: R -> R -> R
  for ~a: R
  for ~b: R
  for ~f: @+i: Nat -> R
  for ~g: @+i: Nat -> R
  for ~init: {a == b : R}
  for ~body: @+i: Nat -> {f(i) == g(i) : R}
  for +n: Nat
  {P.sum(~R, ~combine, ~a, ~f, n) == P.sum(~R, ~combine, ~b, ~g, n) : R}

def sum_ext(R, combine, a, b, f, g, init, body, n):
  match n:
    case 0n: init
    case 1n+p:
      +s = P.sum(~R, ~combine, ~a, ~f, p)
      +u = P.sum(~R, ~combine, ~b, ~g, p)
      Equal.trans(R, combine(s, f(p)), combine(u, f(p)), combine(u, g(p)),
        Equal.cong(R, R, x => combine(x, f(p)), s, u, sum_ext(~R, ~combine, ~a, ~b, ~f, ~g, ~init, ~body, p)),
        Equal.cong(R, R, x => combine(u, x), f(p), g(p), body(p)))

# Natural-number addition commutes. Base defines it by recursion on the left.
law add_zero_r:
  for +a: Nat
  {Nat.add(a, 0n) == a : Nat}

def add_zero_r(a):
  match a:
    case 0n:
      {==}
    case 1n+p:
      Equal.cong(Nat, Nat, x => 1n+x, Nat.add(p, 0n), p, add_zero_r(p))

law add_succ_r:
  for +a: Nat
  for +b: Nat
  {Nat.add(a, 1n+b) == 1n+Nat.add(a, b) : Nat}

def add_succ_r(a, b):
  match a:
    case 0n:
      {==}
    case 1n+p:
      Equal.cong(Nat, Nat, x => 1n+x, Nat.add(p, 1n+b), 1n+Nat.add(p, b), add_succ_r(p, b))

law add_comm:
  for +a: Nat
  for +b: Nat
  {Nat.add(a, b) == Nat.add(b, a) : Nat}

def add_comm(a, b):
  match a:
    case 0n:
      Equal.sym(Nat, Nat.add(b, 0n), b, add_zero_r(b))
    case 1n+p:
      Equal.trans(Nat, 1n+Nat.add(p, b), 1n+Nat.add(b, p), Nat.add(b, 1n+p),
        Equal.cong(Nat, Nat, x => 1n+x, Nat.add(p, b), Nat.add(b, p), add_comm(p, b)),
        Equal.sym(Nat, Nat.add(b, 1n+p), 1n+Nat.add(b, p), add_succ_r(b, p)))

# Natural-number addition is associative.
law add_assoc_nat:
  for +a: Nat
  for +b: Nat
  for +c: Nat
  {Nat.add(Nat.add(a, b), c) == Nat.add(a, Nat.add(b, c)) : Nat}

def add_assoc_nat(a, b, c):
  match a:
    case 0n:
      {==}
    case 1n+p:
      Equal.cong(Nat, Nat, x => 1n+x, Nat.add(Nat.add(p, b), c), Nat.add(p, Nat.add(b, c)), add_assoc_nat(p, b, c))

# The first m terms of a sum, then the next n.
law sum_append:
  for ~R: Data
  for ~add: R -> R -> R
  for ~zero: R
  for ~assoc: @x: R -> @y: R -> @z: R -> {add(add(x, y), z) == add(x, add(y, z)) : R}
  for ~unit: @x: R -> {add(x, zero) == x : R}
  for ~f: @+i: Nat -> R
  for +m: Nat
  for +n: Nat
  {P.sum(~R, ~add, ~zero, ~f, Nat.add(n, m)) == add(P.sum(~R, ~add, ~zero, ~f, m), P.sum(~R, ~add, ~zero, ~(+r => f(Nat.add(m, r))), n)) : R}

def sum_append(R, add, zero, assoc, unit, f, m, n):
  match n:
    case 0n:
      Equal.sym(R, add(P.sum(~R, ~add, ~zero, ~f, m), zero), P.sum(~R, ~add, ~zero, ~f, m), unit(P.sum(~R, ~add, ~zero, ~f, m)))
    case 1n+q:
      +head = P.sum(~R, ~add, ~zero, ~f, m)
      +tail = P.sum(~R, ~add, ~zero, ~(+r => f(Nat.add(m, r))), q)
      +both = P.sum(~R, ~add, ~zero, ~f, Nat.add(q, m))
      Equal.trans(R, add(both, f(Nat.add(q, m))), add(add(head, tail), f(Nat.add(m, q))), add(head, add(tail, f(Nat.add(m, q)))),
        Equal.trans(R, add(both, f(Nat.add(q, m))), add(add(head, tail), f(Nat.add(q, m))), add(add(head, tail), f(Nat.add(m, q))),
          Equal.cong(R, R, x => add(x, f(Nat.add(q, m))), both, add(head, tail), sum_append(~R, ~add, ~zero, ~assoc, ~unit, ~f, m, q)),
          Equal.cong(Nat, R, k => add(add(head, tail), f(k)), Nat.add(q, m), Nat.add(m, q), add_comm(q, m))),
        assoc(head, tail, f(Nat.add(m, q))))

# A sum over a * b terms, taken b at a time.
law sum_split:
  for ~R: Data
  for ~add: R -> R -> R
  for ~zero: R
  for ~assoc: @x: R -> @y: R -> @z: R -> {add(add(x, y), z) == add(x, add(y, z)) : R}
  for ~unit: @x: R -> {add(x, zero) == x : R}
  for ~f: @+i: Nat -> R
  for +a: Nat
  for +b: Nat
  {P.sum(~R, ~add, ~zero, ~f, Nat.mul(a, b)) == P.sum(~R, ~add, ~zero, ~(+c => P.sum(~R, ~add, ~zero, ~(+r => f(Nat.add(Nat.mul(c, b), r))), b)), a) : R}

def sum_split(R, add, zero, assoc, unit, f, a, b):
  match a:
    case 0n:
      {==}
    case 1n+p:
      +whole = P.sum(~R, ~add, ~zero, ~f, Nat.mul(p, b))
      +rows = P.sum(~R, ~add, ~zero, ~(+c => P.sum(~R, ~add, ~zero, ~(+r => f(Nat.add(Nat.mul(c, b), r))), b)), p)
      +last = P.sum(~R, ~add, ~zero, ~(+r => f(Nat.add(Nat.mul(p, b), r))), b)
      Equal.trans(R, P.sum(~R, ~add, ~zero, ~f, Nat.add(b, Nat.mul(p, b))), add(whole, last), add(rows, last),
        sum_append(~R, ~add, ~zero, ~assoc, ~unit, ~f, Nat.mul(p, b), b),
        Equal.cong(R, R, x => add(x, last), whole, rows, sum_split(~R, ~add, ~zero, ~assoc, ~unit, ~f, p, b)))

# Sums whose terms need only agree below the size. A premise can be used once, so the
# two facts a step needs travel as a pair.
law lt_self:
  for +p: Nat
  {Nat.is_lt(p, 1n+p) == True{} : Bool}

def lt_self(p):
  match p:
    case 0n:
      {==}
    case 1n+q:
      lt_self(q)

law lt_add:
  for +p: Nat
  for +d: Nat
  {Nat.is_lt(p, 1n+Nat.add(p, d)) == True{} : Bool}

def lt_add(p, d):
  match p:
    case 0n:
      {==}
    case 1n+q:
      lt_add(q, d)

# From "p + 1 and d more reach the bound": p and d + 1 more reach it, and p is below it.
law step_down:
  for ~bound: Nat
  for +p: Nat
  for +d: Nat
  for fits: {Nat.add(1n+p, d) == bound : Nat}
  {Nat.add(p, 1n+d) == bound : Nat} & {Nat.is_lt(p, bound) == True{} : Bool}

def step_down(bound, p, d, fits):
  %fits : {Nat.add(p, 1n+d) == _ : Nat} & {Nat.is_lt(p, _) == True{} : Bool}
  (add_succ_r(p, d), lt_add(p, d))

# One more term than p, when the terms up to p are below the bound.
law sum_cong_upto:
  for ~R: Data
  for ~combine: R -> R -> R
  for ~init: R
  for ~f: @+i: Nat -> R
  for ~g: @+i: Nat -> R
  for ~bound: Nat
  for ~pointwise: @+i: Nat -> @below: {Nat.is_lt(i, bound) == True{} : Bool} -> {f(i) == g(i) : R}
  for +p: Nat
  for +d: Nat
  for both: {Nat.add(p, 1n+d) == bound : Nat} & {Nat.is_lt(p, bound) == True{} : Bool}
  {combine(P.sum(~R, ~combine, ~init, ~f, p), f(p)) == combine(P.sum(~R, ~combine, ~init, ~g, p), g(p)) : R}

def sum_cong_upto(R, combine, init, f, g, bound, pointwise, p, d, both):
  match p:
    case 0n:
      (rest, below) = both
      Equal.cong(R, R, x => combine(init, x), f(0n), g(0n), pointwise(0n, below))
    case 1n+q:
      (rest, below) = both
      +s = P.sum(~R, ~combine, ~init, ~f, 1n+q)
      +u = P.sum(~R, ~combine, ~init, ~g, 1n+q)
      Equal.trans(R, combine(s, f(1n+q)), combine(u, f(1n+q)), combine(u, g(1n+q)),
        Equal.cong(R, R, x => combine(x, f(1n+q)), s, u,
          sum_cong_upto(~R, ~combine, ~init, ~f, ~g, ~bound, ~pointwise, q, 1n+d, step_down(~bound, q, 1n+d, rest))),
        Equal.cong(R, R, x => combine(u, x), f(1n+q), g(1n+q), pointwise(1n+q, below)))

law add_one_r:
  for +a: Nat
  {Nat.add(a, 1n) == 1n+a : Nat}

def add_one_r(a):
  Equal.trans(Nat, Nat.add(a, 1n), 1n+Nat.add(a, 0n), 1n+a, add_succ_r(a, 0n),
    Equal.cong(Nat, Nat, x => 1n+x, Nat.add(a, 0n), a, add_zero_r(a)))

# The last index of a size that is a successor, and the count that reaches it.
law last_below:
  for ~bound: Nat
  for ~pred: Nat
  for ~succ: {bound == 1n+pred : Nat}
  {Nat.add(pred, 1n) == bound : Nat} & {Nat.is_lt(pred, bound) == True{} : Bool}

def last_below(bound, pred, succ):
  %Equal.sym(Nat, bound, 1n+pred, succ) : {Nat.add(pred, 1n) == _ : Nat} & {Nat.is_lt(pred, _) == True{} : Bool}
  (add_one_r(pred), lt_self(pred))

# A pointwise equality on the terms below the size is enough for the whole fold.
law sum_cong_bounded:
  for ~R: Data
  for ~combine: R -> R -> R
  for ~init: R
  for ~f: @+i: Nat -> R
  for ~g: @+i: Nat -> R
  for ~bound: Nat
  for ~pred: Nat
  for ~succ: {bound == 1n+pred : Nat}
  for ~pointwise: @+i: Nat -> @below: {Nat.is_lt(i, bound) == True{} : Bool} -> {f(i) == g(i) : R}
  {P.sum(~R, ~combine, ~init, ~f, bound) == P.sum(~R, ~combine, ~init, ~g, bound) : R}

def sum_cong_bounded(R, combine, init, f, g, bound, pred, succ, pointwise):
  %Equal.sym(Nat, bound, 1n+pred, succ) : {P.sum(~R, ~combine, ~init, ~f, _) == P.sum(~R, ~combine, ~init, ~g, _) : R}
  sum_cong_upto(~R, ~combine, ~init, ~f, ~g, ~bound, ~pointwise, pred, 0n, last_below(~bound, ~pred, ~succ))

# Four terms regrouped: (a + b) + (c + d) is (a + c) + (b + d).
law add_swap4:
  for ~R: Data
  for ~add: R -> R -> R
  for ~assoc: @x: R -> @y: R -> @z: R -> {add(add(x, y), z) == add(x, add(y, z)) : R}
  for ~comm: @x: R -> @y: R -> {add(x, y) == add(y, x) : R}
  for +a: R
  for +b: R
  for +c: R
  for +d: R
  {add(add(a, b), add(c, d)) == add(add(a, c), add(b, d)) : R}

def add_swap4(R, add, assoc, comm, a, b, c, d):
  Equal.trans(R, add(add(a, b), add(c, d)), add(a, add(b, add(c, d))), add(add(a, c), add(b, d)),
    assoc(a, b, add(c, d)),
    Equal.trans(R, add(a, add(b, add(c, d))), add(a, add(c, add(b, d))), add(add(a, c), add(b, d)),
      Equal.cong(R, R, x => add(a, x), add(b, add(c, d)), add(c, add(b, d)),
        Equal.trans(R, add(b, add(c, d)), add(add(b, c), d), add(c, add(b, d)),
          Equal.sym(R, add(add(b, c), d), add(b, add(c, d)), assoc(b, c, d)),
          Equal.trans(R, add(add(b, c), d), add(add(c, b), d), add(c, add(b, d)),
            Equal.cong(R, R, x => add(x, d), add(b, c), add(c, b), comm(b, c)),
            assoc(c, b, d)))),
      Equal.sym(R, add(add(a, c), add(b, d)), add(a, add(c, add(b, d))), assoc(a, c, add(b, d)))))

# A sum of zeros is zero.
law sum_zero:
  for ~R: Data
  for ~add: R -> R -> R
  for ~zero: R
  for ~unit: @x: R -> {add(x, zero) == x : R}
  for +n: Nat
  {P.sum(~R, ~add, ~zero, ~(+i => zero), n) == zero : R}

def sum_zero(R, add, zero, unit, n):
  match n:
    case 0n:
      {==}
    case 1n+p:
      Equal.trans(R, add(P.sum(~R, ~add, ~zero, ~(+i => zero), p), zero), P.sum(~R, ~add, ~zero, ~(+i => zero), p), zero,
        unit(P.sum(~R, ~add, ~zero, ~(+i => zero), p)),
        sum_zero(~R, ~add, ~zero, ~unit, p))

# The sum of termwise sums is the sum of the two sums.
law sum_add:
  for ~R: Data
  for ~add: R -> R -> R
  for ~zero: R
  for ~assoc: @x: R -> @y: R -> @z: R -> {add(add(x, y), z) == add(x, add(y, z)) : R}
  for ~comm: @x: R -> @y: R -> {add(x, y) == add(y, x) : R}
  for ~unit: @x: R -> {add(x, zero) == x : R}
  for ~u: @+i: Nat -> R
  for ~v: @+i: Nat -> R
  for +n: Nat
  {P.sum(~R, ~add, ~zero, ~(+i => add(u(i), v(i))), n) == add(P.sum(~R, ~add, ~zero, ~u, n), P.sum(~R, ~add, ~zero, ~v, n)) : R}

def sum_add(R, add, zero, assoc, comm, unit, u, v, n):
  match n:
    case 0n:
      Equal.sym(R, add(zero, zero), zero, unit(zero))
    case 1n+p:
      +su = P.sum(~R, ~add, ~zero, ~u, p)
      +sv = P.sum(~R, ~add, ~zero, ~v, p)
      +both = P.sum(~R, ~add, ~zero, ~(+i => add(u(i), v(i))), p)
      Equal.trans(R, add(both, add(u(p), v(p))), add(add(su, sv), add(u(p), v(p))), add(add(su, u(p)), add(sv, v(p))),
        Equal.cong(R, R, x => add(x, add(u(p), v(p))), both, add(su, sv), sum_add(~R, ~add, ~zero, ~assoc, ~comm, ~unit, ~u, ~v, p)),
        add_swap4(~R, ~add, ~assoc, ~comm, su, sv, u(p), v(p)))

# Two nested sums, in either order.
law sum_swap:
  for ~R: Data
  for ~add: R -> R -> R
  for ~zero: R
  for ~assoc: @x: R -> @y: R -> @z: R -> {add(add(x, y), z) == add(x, add(y, z)) : R}
  for ~comm: @x: R -> @y: R -> {add(x, y) == add(y, x) : R}
  for ~unit: @x: R -> {add(x, zero) == x : R}
  for ~g: @+i: Nat -> @+j: Nat -> R
  for +a: Nat
  for +b: Nat
  {P.sum(~R, ~add, ~zero, ~(+i => P.sum(~R, ~add, ~zero, ~(+j => g(i, j)), b)), a) == P.sum(~R, ~add, ~zero, ~(+j => P.sum(~R, ~add, ~zero, ~(+i => g(i, j)), a)), b) : R}

def sum_swap(R, add, zero, assoc, comm, unit, g, a, b):
  match a:
    case 0n:
      Equal.sym(R, P.sum(~R, ~add, ~zero, ~(+j => zero), b), zero, sum_zero(~R, ~add, ~zero, ~unit, b))
    case 1n+p:
      +rows = P.sum(~R, ~add, ~zero, ~(+i => P.sum(~R, ~add, ~zero, ~(+j => g(i, j)), b)), p)
      +cols = P.sum(~R, ~add, ~zero, ~(+j => P.sum(~R, ~add, ~zero, ~(+i => g(i, j)), p)), b)
      +last = P.sum(~R, ~add, ~zero, ~(+j => g(p, j)), b)
      +wide = P.sum(~R, ~add, ~zero, ~(+j => add(P.sum(~R, ~add, ~zero, ~(+i => g(i, j)), p), g(p, j))), b)
      Equal.trans(R, add(rows, last), add(cols, last), wide,
        Equal.cong(R, R, x => add(x, last), rows, cols, sum_swap(~R, ~add, ~zero, ~assoc, ~comm, ~unit, ~g, p, b)),
        Equal.sym(R, wide, add(cols, last),
          sum_add(~R, ~add, ~zero, ~assoc, ~comm, ~unit, ~(+j => P.sum(~R, ~add, ~zero, ~(+i => g(i, j)), p)), ~(+j => g(p, j)), b)))

# A factor that does not depend on the index moves out of a sum.
law sum_scale:
  for ~R: Data
  for ~add: R -> R -> R
  for ~mul: R -> R -> R
  for ~neg: R -> R
  for ~zero: R
  for ~assoc: @x: R -> @y: R -> @z: R -> {add(add(x, y), z) == add(x, add(y, z)) : R}
  for ~unit: @x: R -> {add(x, zero) == x : R}
  for ~inv: @x: R -> {add(x, neg(x)) == zero : R}
  for ~dist: @x: R -> @y: R -> @z: R -> {mul(x, add(y, z)) == add(mul(x, y), mul(x, z)) : R}
  for ~f: @+i: Nat -> R
  for +n: Nat
  for +k: R
  {P.sum(~R, ~add, ~zero, ~(+i => mul(k, f(i))), n) == mul(k, P.sum(~R, ~add, ~zero, ~f, n)) : R}

def sum_scale(R, add, mul, neg, zero, assoc, unit, inv, dist, f, n, k):
  match n:
    case 0n:
      Equal.sym(R, mul(k, zero), zero, mul_zero(~R, ~add, ~mul, ~neg, ~zero, ~assoc, ~unit, ~inv, ~dist, k))
    case 1n+p:
      +s = P.sum(~R, ~add, ~zero, ~f, p)
      +scaled = P.sum(~R, ~add, ~zero, ~(+i => mul(k, f(i))), p)
      Equal.trans(R, add(scaled, mul(k, f(p))), add(mul(k, s), mul(k, f(p))), mul(k, add(s, f(p))),
        Equal.cong(R, R, x => add(x, mul(k, f(p))), scaled, mul(k, s), sum_scale(~R, ~add, ~mul, ~neg, ~zero, ~assoc, ~unit, ~inv, ~dist, ~f, p, k)),
        Equal.sym(R, mul(k, add(s, f(p))), add(mul(k, s), mul(k, f(p))), dist(k, s, f(p))))

# A pointwise equality on the terms below the length is enough, for a length of any form.
law sum_cong_below:
  for ~R: Data
  for ~combine: R -> R -> R
  for ~init: R
  for ~f: @+i: Nat -> R
  for ~g: @+i: Nat -> R
  for +n: Nat
  for pointwise: @+i: Nat -> @+below: {Nat.is_lt(i, n) == True{} : Bool} -> {f(i) == g(i) : R}
  {P.sum(~R, ~combine, ~init, ~f, n) == P.sum(~R, ~combine, ~init, ~g, n) : R}

def sum_cong_below(R, combine, init, f, g, n, pointwise):
  match n:
    case 0n:
      {==}
    case 1n+p:
      sum_cong_upto(~R, ~combine, ~init, ~f, ~g, ~(1n+p), ~(+i => below => pointwise(i, below)), p, 0n, last_below(~(1n+p), ~p, ~{==}))

def lt_true(flag: Bool) -> Type:
  match flag:
    case True{}: Unit
    case False{}: Empty

def lt_void(-T: Type, void: Empty) -> T:
  match void:

def lt_never(-T: Type, wrong: {False{} == True{} : Bool}) -> T:
  no = Equal.sym(Bool, False{}, True{}, wrong)
  lt_void(T, %no : lt_true(_); Unit{})

def lt_below_zero(+j: Nat, +m: Nat, a: {Nat.is_lt(j, 0n) == True{} : Bool}) -> {Nat.is_lt(1n+j, m) == True{} : Bool}:
  match j:
    case 0n: lt_never({Nat.is_lt(1n, m) == True{} : Bool}, a)
    case 1n+k: lt_never({Nat.is_lt(2n+k, m) == True{} : Bool}, a)

# Below 1 + v, and v below m: below m.
law lt_below_succ:
  for +i: Nat
  for +v: Nat
  for +m: Nat
  for a: {Nat.is_lt(i, 1n+v) == True{} : Bool}
  for b: {Nat.is_lt(v, m) == True{} : Bool}
  {Nat.is_lt(i, m) == True{} : Bool}

def lt_below_succ(i, v, m, a, b):
  match i v m:
    case 0n 0n 0n: lt_never({Nat.is_lt(0n, 0n) == True{} : Bool}, b)
    case 0n 0n 1n+q: {==}
    case 0n 1n+w 0n: lt_never({Nat.is_lt(0n, 0n) == True{} : Bool}, b)
    case 0n 1n+w 1n+q: {==}
    case 1n+j 0n m: lt_below_zero(j, m, a)
    case 1n+j 1n+w 0n: lt_never({Nat.is_lt(1n+j, 0n) == True{} : Bool}, b)
    case 1n+j 1n+w 1n+q: lt_below_succ(j, w, q, a, b)

# Below v + 1, and v below m: below m.
law lt_below_add_one:
  for +i: Nat
  for +v: Nat
  for +m: Nat
  for a: {Nat.is_lt(i, Nat.add(v, 1n)) == True{} : Bool}
  for b: {Nat.is_lt(v, m) == True{} : Bool}
  {Nat.is_lt(i, m) == True{} : Bool}

def lt_below_add_one(i, v, m, a, b):
  +moved = Equal.cong(Nat, Bool, x => Nat.is_lt(i, x), 1n+v, Nat.add(v, 1n), Equal.sym(Nat, Nat.add(v, 1n), 1n+v, add_one_r(v)))
  lt_below_succ(i, v, m, Equal.trans(Bool, Nat.is_lt(i, 1n+v), Nat.is_lt(i, Nat.add(v, 1n)), True{}, moved, a), b)

# Below v, and v below m: below m.
law lt_lt_trans:
  for +i: Nat
  for +v: Nat
  for +m: Nat
  for a: {Nat.is_lt(i, v) == True{} : Bool}
  for b: {Nat.is_lt(v, m) == True{} : Bool}
  {Nat.is_lt(i, m) == True{} : Bool}

def lt_lt_trans(i, v, m, a, b):
  match i v m:
    case 0n 0n m: lt_never({Nat.is_lt(0n, m) == True{} : Bool}, a)
    case 0n 1n+w 0n: lt_never({Nat.is_lt(0n, 0n) == True{} : Bool}, b)
    case 0n 1n+w 1n+q: {==}
    case 1n+j 0n m: lt_never({Nat.is_lt(1n+j, m) == True{} : Bool}, a)
    case 1n+j 1n+w 0n: lt_never({Nat.is_lt(1n+j, 0n) == True{} : Bool}, b)
    case 1n+j 1n+w 1n+q: lt_lt_trans(j, w, q, a, b)

# Below v, and v below 1 + m: below m.
law lt_pred:
  for +j: Nat
  for +v: Nat
  for +m: Nat
  for a: {Nat.is_lt(j, v) == True{} : Bool}
  for b: {Nat.is_lt(v, 1n+m) == True{} : Bool}
  {Nat.is_lt(j, m) == True{} : Bool}

def lt_pred(j, v, m, a, b):
  match v:
    case 0n:
      lt_never({Nat.is_lt(j, m) == True{} : Bool},
        Equal.trans(Bool, False{}, Nat.is_lt(j, 0n), True{}, Equal.sym(Bool, Nat.is_lt(j, 0n), False{}, lt_zero(j)), a))
    case 1n+w:
      lt_below_succ(j, w, m, a, b)

# The only number below 1 is 0.
law lt_one_zero:
  for +j: Nat
  for a: {Nat.is_lt(j, 1n) == True{} : Bool}
  {j == 0n : Nat}

def lt_one_zero(j, a):
  match j:
    case 0n:
      {==}
    case 1n+k:
      lt_never({1n+k == 0n : Nat},
        Equal.trans(Bool, False{}, Nat.is_lt(k, 0n), True{}, Equal.sym(Bool, Nat.is_lt(k, 0n), False{}, lt_zero(k)), a))
