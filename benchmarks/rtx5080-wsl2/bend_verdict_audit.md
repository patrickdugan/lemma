# Bend 2.0.40 `--verdict` vs `--check-only` Soundness Audit

- **Bend version**: `bend 2.0.40`
- **Lean version**: `Lean (version 4.34.0, x86_64-unknown-linux-gnu, commit 293d5d0c0c3f3dded4688b3ccd6a33939ac5102b, Release)`
- **Compiled BendTT kernel**: `~/.bend/bendtt/a3833940d171cdc9/bendtt` (5.51 MB, built automatically on first `--verdict` invocation)

## Findings

1. **Why `--check-only` does NOT preserve the full `--verdict` guarantee**:
   - `bend <file> --check-only` runs Bend2's surface type/termination/`@unsafe` checker and prints:
     ```
     ALL PROOFS CHECK
     Use --verdict for mathematical validity.
     ```
   - `bend <file> --verdict` runs Bend2's checker **and then re-checks every definition a second time** inside the small Lean-verified `BendTT` kernel (`bend2/bendtt.lean`), which has a machine-checked proof in Lean that no accepted definition inhabits `Empty` and that live code halts.
   - Per `docs/verification-boundaries.md`:
     - Flat/row-loop kernel proofs (`lemma/prove.py:_bend`, importing `Kernel.bend`) use `--check-only` because `Kernel.bend` currently uses features outside BendTT's formalization scope (`BendTT: out of scope: a template argument that depends on a run-time value` verified directly via `bend lemma/bend/Kernel.bend --verdict`).
     - Structural control-flow certificates (`lemma/prove.py:check_generated`, importing `Fold.bend` / `Progress.bend`) specifically use `bend --verdict`, staying inside the Lean-verified BendTT kernel.

2. **Empirical Comparison (`Progress.bend` & Negative Soundness Probes)**:

| Probe | `--check-only` | `--verdict` (Lean v4.34.0 BendTT) |
|---|---|---|
| `lemma/bend/Progress.bend` (valid structural proof) | PASS (`0.37 s`, warns `Use --verdict for mathematical validity.`) | **PASS** (`0.47 s`, clean `ALL PROOFS CHECK`) |
| `lemma/bend/Kernel.bend` (flat kernel semantics) | PASS | FAIL (`BendTT: out of scope: template argument depends on run-time value`) |
| `NonTerm.bend` (`def loop(n) -> Empty: loop(n)`) | REJECT (RC=1, termination check) | REJECT (RC=1, termination check) |
| `Unsafe.bend` (`@unsafe def cheat() -> Empty`) | REJECT (RC=1, unsafe check) | REJECT (RC=1, unsafe check) |
| `DeadLoop.bend` (non-terminating helper alongside valid def) | REJECT (RC=1, termination check) | REJECT (RC=1, termination check) |
| `Hole.bend` (`?` open goal) | REJECT (RC=1, parse/goal check) | REJECT (RC=1, parse/goal check) |

3. **Full Structural Verification Suite Under Real `--verdict`**:
   - `LEMMA_STRICT=1 LEMMA_LLM=0 pytest tests/test_fold_soundness.py tests/test_bend_verdict.py -v` -> **6 passed** (even with `~/.elan/bin` omitted from `PATH`, via `_verdict_env()` auto-discovery).
   - `LEMMA_LLM=0 pytest tests/test_fold_soundness.py tests/test_product_alignment.py tests/test_product_compile.py tests/test_sequence_certificate.py -q` -> **30 passed in 50.35s**.

4. **Conclusion & Patch Update**:
   - Silently falling back to `--check-only` in `check_generated()` **weakens** the intended BendTT Lean-kernel guarantee (expanding the TCB from the Lean-verified `bendtt` kernel back to Bend2's unverified frontend).
   - Updated `lemma/prove.py` so `check_generated()` **always** enforces `--verdict` by default and under `LEMMA_STRICT=1`, auto-discovers `~/.elan/bin/lean` for non-login shells, and restricts `--check-only` to explicit non-strict opt-in (`LEMMA_BEND_ALLOW_CHECK_ONLY=1` with `LEMMA_STRICT != 1`).
