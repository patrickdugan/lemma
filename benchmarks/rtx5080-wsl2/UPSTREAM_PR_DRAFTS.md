# Prepared Upstream PRs for `Fortuna-laboratories/lemma`

All three branches are based cleanly off `upstream/main` (`3addd82`) and pushed to the user fork `patrickdugan/lemma`. Per repository policy (`CONTRIBUTING.md`), all three touch non-Tier-1 paths and are classified as **Tier 2** (verified locally via `scripts/check_tier1_pr.py --base upstream/main`). No upstream PRs have been opened yet pending explicit human review/approval.

---

## PR 1 — Windows/WSL2 LF Line Endings (`.gitattributes`)

- **Branch**: `patrickdugan:pr/windows-wsl2-lf` (`fea49a7`)
- **Compare URL**: https://github.com/Fortuna-laboratories/lemma/compare/main...patrickdugan:lemma:pr/windows-wsl2-lf
- **Files**: `.gitattributes` (+9)
- **Tier Classification**: Tier 2 (`[tier-2] .gitattributes`)
- **Suggested Title**: `chore: enforce LF line endings via .gitattributes for Windows/WSL2 clones`
- **Summary**:
  - `lemma/clang.py:screen()` explicitly rejects `\r` (`"no carriage returns"`), and `tests/test_shipped_candidate.py` compares `candidate.cu` byte-for-byte (`read_bytes() == shipped`).
  - Cloning on Windows with default `core.autocrlf=true` checks out `.cu` and `.bend` files with CRLF, causing `test_replay_runs_the_cuda_the_llm_wrote_for_it` to fail under WSL2 even though Bend and NVRTC succeed.
  - Adding `.gitattributes` enforcing `eol=lf` on text, `.cu`, `.bend`, `.bend.in`, `.lm`, `.py`, `.sh`, and `.ts` files fixes Windows/WSL2 checkouts cleanly.
- **Verification**:
  - `PYTHONPATH=. LEMMA_LLM=0 pytest tests/test_shipped_candidate.py -q` -> **10 passed** (previously 2 failed on `\n != \r`).

---

## PR 2 — Bend 2.0.40 `--verdict` Lean Discovery & Strict Guard (`lemma/prove.py`)

- **Branch**: `patrickdugan:pr/bend-verdict-compat` (`5f65519`)
- **Compare URL**: https://github.com/Fortuna-laboratories/lemma/compare/main...patrickdugan:lemma:pr/bend-verdict-compat
- **Files**: `lemma/prove.py` (+28/-3), `tests/test_bend_verdict.py` (+28)
- **Tier Classification**: Tier 2 (`[tier-2] lemma/prove.py`, `tests/test_bend_verdict.py`)
- **Suggested Title**: `fix(prove): discover ~/.elan/bin for bend --verdict and guard optional --check-only`
- **Summary**:
  - Bend 2.0.40 runs `--verdict` by re-checking proofs in the Lean-verified `BendTT` kernel (`leanprover/lean4:v4.34.0`, installed via `elan` into `~/.elan/bin/lean`).
  - Non-login shells (including WSL2, CI, and IDE test runners) often omit `~/.elan/bin` from `PATH`, causing `check_generated()` to fail even when Lean v4.34.0 is installed.
  - This change:
    1. Preserves `--verdict` as the unconditional default and **always** enforces `--verdict` when `LEMMA_STRICT=1` (never silently downgrading verification guarantees).
    2. Prepends `~/.elan/bin` to the `bend --verdict` subprocess `PATH` when `$BENDTT` is unset, `lean` is not on `PATH`, and `~/.elan/bin/lean` exists.
    3. Allows an explicit non-strict opt-in (`LEMMA_BEND_ALLOW_CHECK_ONLY=1` with `LEMMA_STRICT != 1`) only for local dev environments without Lean, with the flag included in the LRU cache key.
- **Verification**:
  - Tested with Lean `v4.34.0` + Bend `2.0.40` (without `~/.elan/bin` in `PATH`):
    - `LEMMA_STRICT=1 LEMMA_LLM=0 pytest tests/test_fold_soundness.py tests/test_bend_verdict.py -v` -> **6 passed**
    - `LEMMA_LLM=0 pytest tests/test_fold_soundness.py tests/test_product_alignment.py tests/test_product_compile.py tests/test_sequence_certificate.py -q` -> **30 passed**

---

## PR 3 — Optional Local OpenAI-Compatible LLM Backend (`lemma/llm.py`, `lemma/verify.py`)

- **Branch**: `patrickdugan:pr/openai-compat-backend` (`0e2742e`)
- **Compare URL**: https://github.com/Fortuna-laboratories/lemma/compare/main...patrickdugan:lemma:pr/openai-compat-backend
- **Files**: `lemma/llm.py` (+157/-1), `lemma/verify.py` (+1/-1), `tests/test_openai_compat.py` (+111)
- **Tier Classification**: Tier 2 (`[tier-2] lemma/llm.py`, `lemma/verify.py`, `tests/test_openai_compat.py`)
- **Suggested Title**: `feat(llm): add optional stdlib OpenAI-compatible HTTP backend (LEMMA_OPENAI_BASE_URL)`
- **Summary**:
  - Adds a zero-dependency (`urllib.request`) OpenAI-compatible `/v1/chat/completions` loop in `lemma/llm.py` activated **only** when `LEMMA_OPENAI_BASE_URL` is set (enabling local servers such as `llama-server` / vLLM without requiring the `pi` CLI).
  - Supports native OpenAI `tool_calls` (`check_kernel`, `submit_kernel`), graceful fenced-CUDA fallback for smaller local models, `effort="off"` thinking disable (`chat_template_kwargs`), and writes a resumable `.jsonl` session transcript matching the `pi` session layout.
  - Routes every candidate through the unmodified `KernelTools` -> Clang -> Lifter -> Bend -> NVRTC admission gate; leaves default `pi` CLI behavior 100% untouched when `LEMMA_OPENAI_BASE_URL` is unset.
- **Verification**:
  - `LEMMA_LLM=0 pytest tests/test_openai_compat.py tests/test_compile.py tests/test_llm_cuda_only.py tests/test_admission.py -q` -> **126 passed, 2 skipped**
  - End-to-end fresh kernel generation (`LEMMA_STRICT=1`, `LEMMA_DEVICE=gpu`) verified on RTX 5080 via local `llama-server` (`Qwen3-4B-Instruct-2507-Q8_0` and `Inkling-2-Mini`).
