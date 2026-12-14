# Veri v0 — feasibility report (INTERIM)

**Status, 2026-12-14:** the language, the task bank and the baseline measurements are done.
**The GRPO training is not done:** the first run crashed Windows on the training PC after 13 steps
(see "Problems"), and the user chose not to relaunch that night. So this report has **no "after RL"
number yet**. Everything below is measured, nothing is projected.

Code: `~/llm-lang-v0` on alphanow (local git repo, no remote).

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
| Expressions | `+ - * // %` (no `/`), comparisons incl. chains, `and or not`, `in`, ternary, indexing, slices, list literals, comprehensions, `xs + ys` |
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
  2 example functions (not from the task bank). The task's contracts are always re-enforced by the
  grader, even if the model drops them.

## 4. Setup

- Model: **Qwen2.5-Coder-1.5B-Instruct**. It is the most relevant small code-instruct model; the
  Qwen3-Coder family has no model under 30B-A3B.
- alphanow: RTX 5080 16 GB, WSL2. Python 3.12 venv via uv; torch 2.11+cu128, transformers 5.27,
  TRL 1.20, peft 0.22.
- pass@1 is measured two ways: **greedy** (1 sample) and **sampled** (T = 0.8, 8 samples per task,
  pass@1 = mean success rate). Max 512 new tokens.
- Planned GRPO: LoRA r=32 on all projections, 4 tasks × 8 completions per step, lr 2e-5, β = 0,
  T = 0.9, graded reward = 0.1 (parses) + 0.2 (passes the checker) + 0.7 × (fraction of tests passed).

## 5. Results

### pass@1 on the 24 test tasks

| | greedy pass@1 | sampled pass@1 (T=0.8, n=8) |
|---|---|---|
| Veri, before RL | **45.8%** (11/24) | **14.6%** |
| Veri, after RL | *not measured (training crashed)* | *not measured* |
| Python, same model | **91.7%** (22/24) | **78.6%** |

![pass@1](figures/pass_at_1.png)

On the 48 training tasks: Veri 39.6% greedy / 18.5% sampled; Python 91.7% / 88.8%.

**Where Veri fails, before RL (test tasks):**

| | greedy | sampled |
|---|---|---|
| program parses | 79% | 29% |
| passes the static checker | 71% | 21% |
| mean fraction of tests passed | 61% | 17% |

With sampling, the model mostly drifts to other syntaxes: braces and `;` (Dafny/C-like
`function f(n: int) returns(int) { ... }`), example code at top level, `y: int = ...` without `let`,
`result` used without declaration. Once a Veri program parses and passes the checker, it is usually close
to correct. **The gap to Python is mostly a syntax and "language prior" gap.** That is exactly what
RL with an automatic checker reward is supposed to close, so the training step is the key experiment
still missing.

### Bugs flagged vs. silent (before RL, test tasks, all 216 programs per language)

For every failing test run, we look at whether the failure produced an error or a silently wrong answer:

| | failing test runs | silent wrong answer | flagged by an error |
|---|---|---|---|
| Python | 191 | 129 (**68%**) | 62 (32%): NameError 31, TypeError 20, ZeroDivisionError 8, IndexError 3 |
| Veri | 110 | 40 (**36%**) | 70 (64%): ensures 29, index 27, requires 14 |

Not every Veri "flag" is a caught bug, so `analysis.py` separates them: every failing Veri run is
re-executed with **all contracts removed**. If the answer is then correct, the flag was a **false alarm**
from a contract *written by the model* that was too strict. (The specification's own contracts hold on
every expected output by construction, so a false alarm always comes from the model's own contract.)
Otherwise the run is a **genuine bug**, and it counts as *flagged* if it produced a structured error.

| | genuine bug runs | flagged by an error | silent wrong answer | false alarms |
|---|---|---|---|---|
| Python, test | 191 | 62 (**32%**) | 129 (68%) | (no contracts) |
| Veri, test | 84 | 44 (**52%**): index 27, ensures 15, requires 2 | 40 (48%) | 26 |
| Python, train | 281 | 91 (**32%**) | 190 (68%) | (no contracts) |
| Veri, train | 77 | 52 (**68%**): ensures 28, requires 17, index 4, timeout 3 | 25 (32%) | **144** |

- **Encouraging:** when a Veri program is wrong, it reports it with a typed error and a line number
  about 52–68% of the time, against about 32% for Python. The specification contracts catch real wrong
  answers, and forbidding negative indexes turns silent mistakes into errors.
- **Problem:** the model writes many over-strict contracts of its own. On the training tasks, false
  alarms (144) outnumber genuine flagged bugs (52). A language with contracts is only useful if the
  contracts the model writes are right, so this needs its own reward or metric.
- **Limits:** one small model, 24 test tasks; the Veri and Python programs are different programs (the
  Python ones are more often correct), so this compares failure *modes*, not the same bugs.

### GRPO: 13 steps before the crash (not a result)

| | value |
|---|---|
| steps completed | 13 of about 160 planned (100-minute budget) |
| time per step | first step 36.7 s; mean 27 s over 13 steps (range 13.6–46.4 s) |
| peak VRAM | PyTorch reserved **16.7 GB** at step 12 (allocated 8.3 GB); `nvidia-smi` 15.9 / 16.3 GB used |
| mean reward per step | 0.47, 0.41, 0.38, 0.35, 0.37, 0.46, 0.61, 0.41, 0.62, 0.26, 0.55, 0.79, 0.73 |

The rewards vary a lot within each group of 8, so GRPO has a learning signal. 13 noisy steps on
training prompts do not show that learning happened, so this is not reported as evidence.

## 6. Problems encountered

1. **No C compiler on alphanow:** Triton cannot JIT-compile, and two libraries use Triton by default:
   transformers 5 downloads Hub kernels (fixed with `USE_HUB_KERNELS=NO`) and TRL 1.20 uses a Triton
   log-prob kernel (fixed by forcing its pure-PyTorch fallback). No sudo, so installing gcc was not an option.
2. **Windows crash during GRPO:** after about 6 minutes (step 13) Windows hit a bugcheck
   **0x133 DPC_WATCHDOG_VIOLATION** and rebooted (minidump `C:\WINDOWS\Minidump\121326-10843-01.dmp`).
   Just before, the GPU was at 100% with memory pinned at 15.9 / 16.3 GB, and PyTorch had reserved more
   than the card holds. Most likely cause (not confirmed without analysing the dump): memory
   over-subscription spilling into WDDM shared memory under WSL2, which the NVIDIA driver handles badly.
   The run had no checkpoint yet. Mitigations, already in `train_grpo.py` but **not tested yet**: hard cap
   `torch.cuda.set_per_process_memory_fraction(0.75)` (an OOM then raises in Python instead of spilling),
   `expandable_segments`, micro-batch 8 → 4, max completion 400 → 320 tokens, checkpoint every 20 steps.
3. After the reboot the machine was unreachable over SSH for the night (probably asleep or WSL
   stopped); the bug analysis ran the next morning, on CPU only.
4. Minor: my first launch did not start because of a shell `cd` in a background subshell.

## 7. Honest next steps

1. **Run the GRPO training** with the memory guard rails (about 100 min) and measure Veri after RL on
   the test tasks. This is the core missing number; without it, the project is only "a language plus
   a baseline".
2. Re-run `analysis.py` after RL: does training reduce the false alarms, or make them worse (the
   reward does not penalise over-strict contracts that also fail on correct code paths)?
3. If RL closes most of the syntax gap, the interesting question becomes: does the model write
   *useful* contracts, or contracts that are too strict? Add a penalty for false alarms, or score
   contracts against the reference solution.
4. Make the comparison fairer: Python with the same contracts written as `assert`s, more test tasks (24
   is coarse: one task = 4.2 points), several seeds.
5. Analyse the Windows minidump to confirm the crash cause before longer runs.

## 8. Reproduce

```bash
cd ~/llm-lang-v0 && . .venv/bin/activate
python -m pytest -q test_veri.py           # 31 language tests
python tasks.py                            # build + verify the 72 tasks -> data/tasks.json
python harness.py                          # references score 100% in Veri and Python
python evaluate.py --langs veri,py --split test --tag base
python train_grpo.py --max_steps 400 --time_limit_min 100
python evaluate.py --langs veri --split test --adapter runs/grpo/final --tag rl
python analysis.py base_veri_test rl_veri_test base_py_test && python plots.py
```
