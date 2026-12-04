# The two definitions every lemma law is stated with.  Trusted, and tiny.
import Base

# z + f(0) + f(1) + ... + f(n-1), associated to the left: exactly what the
# accumulator loop `s = z; for (k = 0; k < n; k++) s += f(k);` computes.
def sum(~R: Data, ~add: R -> R -> R, ~z: R, ~f: @+i: Nat -> R, +n: Nat) -> R:
  match n:
    case 0n:
      z
    case 1n+p:
      add(sum(~R, ~add, ~z, ~f, p), f(p))

# `x` where the condition holds, `y` elsewhere.
def sel(~R: Data, b: Bool, x: R, y: R) -> R:
  match b:
    case True{}:
      x
    case False{}:
      y
