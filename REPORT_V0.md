# Veri v0: feasibility report

**Date:** 2026-12-14. Code: `~/llm-lang-v0` on alphanow (local git repo, no remote). All numbers below
are measured; nothing is projected.

**Results in brief:**

1. **Learnable language: yes.** A 1.5B model taught Veri by reinforcement learning alone, with no
   Veri training data, goes from **45.8% to 75.0% pass@1** (greedy) on 24 unseen test tasks, and from
   **14.6% to 74.5%** with sampling. The same model in Python scores 91.7% / 78.6%.
2. **Verifiability: no gain yet, and this RL setup made it worse.** The model learned to drop every
   contract it used to write, and the reward did nothing to stop it. After RL only 13% of its wrong runs
   are flagged by an error (52% before RL, 32% for Python). The project needs a reward that values good
   contracts.

## 1. Idea in one paragraph

Design a tiny programming language whose code is *checkable by a machine*: explicit types, `requires` /
`ensures` contracts executed at run time, and errors returned as structured JSON (`kind`, `line`,
`message`). Teach it to a small open model with reinforcement learning (GRPO), using the checker and the
tests as an automatic reward, so no training data in the language is needed. Then compare with the same
model writing Python. The motivation is reliability, not token savings.

## 2. The language: Veri

Python-like syntax (so the model can transfer what it knows), but stricter:

| Feature | Veri rule |
|---|---|
| Types | `int`, `bool`, `list[int]`; every parameter and return value annotated; static type checking |
| Variables | must be declared: `let total: int = 0`; block scope; no shadowing; params reassignable |
| Contracts | `requires <bool>` / `ensures <bool>` at the start of the body, checked at every call / return; `result` = returned value; `ensures` sees the parameters' entry values |
| Control flow | `if/elif/else`, `while`, `for x in <list>`, `break`, `continue`, `return`, `assert`, recursion, helper functions |
| Expressions | `+ - * // %` (no `/`, no `**`), comparisons incl. chains, `and or not`, `in`, ternary, indexing, slices, list literals, comprehensions, `xs + ys` |
| Builtins | `len abs min max sum sorted reversed range all any`; method: `xs.append(v)` only |
| Deliberately absent | truthiness (`if xs:` is a type error), negative indexes (`xs[-1]` is a run-time error), strings, tuples, dicts, `None`, imports |
| Semantics | lists are values (copied on assignment / call): no aliasing |

Error kinds (every error is JSON): `parse_error`, `type_error`, `name_error`, `missing_return`,
`signature_mismatch`, `requires_violation`, `ensures_violation`, `assert_violation`, `index_error`,
`zero_division`, `timeout` (execution budget), `recursion_limit`, `runtime_error`. Example:

```json
{"kind": "ensures_violation", "line": 4,
 "message": "postcondition of 'f' failed: `ensures result > x` with x=2, result=2 (returned at line 5)"}
```

Implementation: `veri.py` (lexer with INDENT/DEDENT, recursive-descent parser, static checker,
tree-walking interpreter with an execution budget), about 1,300 lines of Python with no dependencies;
`test_veri.py`: **31 unit tests, all passing.**

## 3. Tasks

- **72 tasks**: 20 arithmetic, 10 conditionals, 42 list manipulation (`tasks.py`).
- Each task has a Veri signature with contracts (the specification), a **reference solution in Python and
  in Veri**, and tests: 2–5 hand-written examples plus random inputs filtered by the preconditions.
  **802 tests** in total.
- Build-time check: on every test, the Python and Veri references return the same value (and type), and
  every contract holds. In the harness, both references score 100%.
- Split, stratified by category: **48 training tasks / 24 test tasks**. Test tasks are never used in training.
- Prompts: the model sees the description, the signature (+ contracts for Veri, or the same constraints
  as text for Python) and 2 examples. The Veri prompt also contains a one-page language spec with
  2 example functions (not from the task bank). The grader always re-enforces the task's contracts,
  even if the model drops them.

## 4. Setup

- Model: **Qwen2.5-Coder-1.5B-Instruct**. It is the most relevant small code-instruct model; the
  Qwen3-Coder family has no model under 30B-A3B.
- alphanow: RTX 5080 16 GB, WSL2. Python 3.12 venv via uv; torch 2.11+cu128, transformers 5.27,
  TRL 1.20, peft 0.22.
- pass@1 is measured two ways: **greedy** (1 sample) and **sampled** (T = 0.8, 8 samples per task,
  pass@1 = mean success rate). Max 512 new tokens.
- GRPO (TRL): LoRA r=32 / alpha=64 on all attention and MLP projections; 4 tasks × 8 completions =
  32 completions per step; lr 2e-5 (constant after 5 warm-up steps); β = 0 (no reference model);
  T = 0.9; max 320 completion tokens; 400 steps. Graded reward = 0.1 (parses) + 0.2 (passes the static
  checker) + 0.7 × (fraction of tests passed).

## 5. Results

### pass@1 on the 24 test tasks (never seen in training)

| | greedy pass@1 | sampled pass@1 (T=0.8, n=8) |
|---|---|---|
| Veri, before RL | 45.8% (11/24) | 14.6% |
| **Veri, after RL** | **75.0% (18/24)** | **74.5%** |
| Python, same base model | 91.7% (22/24) | 78.6% |

![pass@1](figures/pass_at_1.png)

| Veri, test tasks | before RL (greedy / sampled) | after RL (greedy / sampled) |
|---|---|---|
| program parses | 79% / 29% | 92% / 92% |
| passes the static checker | 71% / 21% | 92% / 91% |
| mean fraction of tests passed | 61% / 17% | 81% / 81% |

On the 48 **training** tasks, Veri goes from 39.6% to 95.8% greedy (18.5% → 95.6% sampled), against
91.7% for Python. The training tasks were seen about 33 times each, so this mostly measures
memorisation. The test-set numbers are the ones that count.

Before RL, the model mostly failed on syntax. With sampling it drifted to other languages: braces and
`;` (Dafny/C-like `function f(n: int) returns(int) { ... }`), example code at top level, `x: int = ...`
without `let`. RL fixed most of this. The remaining test failures are concentrated in 6 tasks:
`is_prime` (uses `n**0.5`; `**` does not exist in Veri), `reverse_list`, `rotate_left`,
`second_largest`, `nth_smallest` and `sort_desc` (wrong algorithms that the weak specification
contracts do not catch, see below).

### GRPO training

![reward curve](figures/reward_curve.png)

| | value |
|---|---|
| duration | **85.8 min**, 400 steps (12,800 completions) |
| time per step | mean 12.9 s (median 12.3 s); about 27 s for the first steps, then shorter as completions shrink |
| peak VRAM (PyTorch) | **8.0 GB reserved** (7.75 GB allocated), under a 12 GB cap set on purpose |
| whole card (`nvidia-smi`) | about 10 GB, up to 15.9 GB while Windows apps were also using the GPU |
| mean reward | 0.58 over the first 20 steps → 0.98 over the last 20 |
| programs passing all tests | 47% → 95% |
| completion length | down to about 61 tokens at the end (short, contract-free functions) |

![VRAM and time](figures/vram_time.png)

The reward saturates around step 100. After that, most groups of 8 completions get identical rewards
(at step 400, every group did), so GRPO has no signal left. About 100 steps (about 25 minutes) would
have given nearly the same model.

### Verifiability: are bugs flagged or silent?

Every failing test run is classified. For Veri, the program is re-run with **all contracts removed**:
- if the answer is then correct, the failure was a **false alarm** from a contract *written by the
  model* that was too strict (the specification's own contracts hold on every expected output, by
  construction);
- otherwise it is a **genuine bug**, counted as *flagged* if it produced a structured error.

| test tasks | genuine bug runs | flagged by an error | silent wrong answer | false alarms |
|---|---|---|---|---|
| Python (same base model) | 191 | 62 (**32%**) | 129 | (no contracts) |
| Veri, before RL | 84 | 44 (**52%**): index 27, ensures 15, requires 2 | 40 | 26 |
| Veri, after RL | 225 | 29 (**13%**): division by zero 14, ensures 13, index 2 | 196 | 0 |

Contracts per Veri program (average over all generated programs):

| | contracts the model wrote itself | specification contracts it kept |
|---|---|---|
| before RL (test / train) | 0.77 / 0.89 | 1.39 / 1.13 |
| after RL (test / train) | **0.00 / 0.00** | **0.00 / 0.00** |

What this means:

- **Before RL**, Veri looked promising: about half of the genuine bugs were flagged, against a third in
  Python. But the model also wrote many over-strict contracts: 26 false alarms on the test tasks, and on
  the training tasks 144 false alarms against 52 flagged bugs.
- **RL removed every contract.** The reward gave nothing for writing contracts, and an over-strict
  contract cost reward, so the cheapest policy was to write none. The specification contracts are still
  enforced, because the grader re-injects them. But they are often weak: for example, `reverse_list`
  only ensures `len(result) == len(xs)`, so a program that copies the list without reversing it fails
  silently. After RL, Veri flags fewer bugs than Python (13% vs 32%). Most failing programs now run
  cleanly, and Python's flagged errors were partly `NameError`s from sloppy code.
- **Caveats:** one small model, one run, 24 test tasks (one task = 4.2 points). The Veri and Python
  programs are different programs, so these numbers compare failure *modes*, not the same bugs.

## 6. Problems encountered

1. **No C compiler on alphanow:** Triton cannot JIT-compile, and two libraries use Triton by default:
   transformers 5 downloads Hub kernels (fixed with `USE_HUB_KERNELS=NO`) and TRL 1.20 uses a Triton
   log-prob kernel (fixed by forcing its pure-PyTorch fallback). No sudo, so installing gcc was not an option.
2. **The first GRPO run crashed Windows** at step 13: bugcheck **0x133 DPC_WATCHDOG_VIOLATION**, then an
   automatic reboot (minidump `C:\WINDOWS\Minidump\121326-10843-01.dmp`). PyTorch had reserved 16.7 GB
   on the 16 GB card; under WSL2 the overflow spills into shared system memory. Most likely cause (not
   confirmed without analysing the dump): the NVIDIA driver choking on that over-subscription. The
   second run used guard rails: `torch.cuda.set_per_process_memory_fraction(0.75)`, `expandable_segments`,
   micro-batches of 4, max 320 completion tokens and a checkpoint every 20 steps. It stayed at 8 GB and
   finished without incident. Windows apps (Steam, Chrome, Parsec…) share the same card, so the whole
   GPU still reached 15.9 GB at times. Avoid gaming on the PC during runs.
3. The machine was unreachable for the night after the crash, so the run moved to the next morning.
4. Minor: a shell `cd` lost in a background subshell, and a waiting loop whose `pgrep` matched itself.

## 7. Honest next steps

1. **Reward the contracts.** A contract should earn reward when it holds on the reference behaviour and
   rejects *mutants* (deliberately broken versions of the solution, which is mutation testing). Without
   this, RL optimises contracts away, as shown above. This is the most important change for the thesis.
2. **Write stronger specification contracts** (e.g. `reverse_list` should check every element), and
   measure how much of the bug detection comes from the task author versus the model.
3. **Stop earlier, or use more tasks.** The reward saturates around step 100 and the training tasks get
   memorised (96% on train vs 75% on test). With hundreds of generated tasks, the test number would be
   less noisy and more convincing.
4. **Fairer comparison:** Python with the same contracts as `assert`s, several seeds, and a larger
   model (3B or 7B fits with LoRA and the same memory cap).
5. Add `**` (or a clearer error message) to Veri: it explains one of the six remaining failures.

## 8. Reproduce

```bash
cd ~/llm-lang-v0 && . .venv/bin/activate
python -m pytest -q test_veri.py           # 31 language tests
python tasks.py                            # build + verify the 72 tasks -> data/tasks.json
python harness.py                          # references score 100% in Veri and Python
python evaluate.py --langs veri,py --split test --tag base
python train_grpo.py --max_steps 400 --time_limit_min 100     # ~86 min on the RTX 5080
python evaluate.py --langs veri --split test --adapter runs/grpo/final --tag rl
python analysis.py base_veri_test rl_veri_test base_py_test && python plots.py
```
