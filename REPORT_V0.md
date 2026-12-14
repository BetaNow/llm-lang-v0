# Veri v0: feasibility report

**Date:** 2026-12-14. Code: `~/llm-lang-v0` on alphanow (local git repo, no remote). All numbers below
are measured; nothing is projected.

**Results in brief:**

1. **Learnable language: yes.** A 1.5B model taught Veri by reinforcement learning alone, with no
   Veri training data, goes from **45.8% to 75.0% pass@1** (greedy) on 24 unseen test tasks, and from
   **14.6% to 74.5%** with sampling. The same model in Python scores 91.7% / 78.6%.
2. **Verifiability: no gain yet.** In run 1 the model learned to drop every contract it used to write.
   Run 2 added a reward for contracts, scored by mutation testing. The model then wrote a contract in 71%
   of its programs, and all of them were sound. But they caught **0% of the mutants**: the model mostly
   restated the preconditions as `ensures` lines. That earns the reward on tasks where no mutant exists and
   costs nothing elsewhere, which is **reward hacking**. Test pass@1 after run 2 is 62.5% greedy (63.5% sampled).
   53% of its wrong runs are flagged, against 32% for Python, but every flag comes from the task's own
   specification contracts, not from the model's.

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
  T = 0.9; max 320 completion tokens; 400 steps. Graded reward (run 1, "v1") = 0.1 (parses) + 0.2 (passes
  the static checker) + 0.7 × (fraction of tests passed). Run 2 uses reward v2 (section 5, "Run 2").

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
| Veri, after RL run 2 | 229 | 122 (**53%**): ensures 91, division by zero 15, index 9, timeout 7 | 107 | 0 |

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

### Run 2: rewarding the model's own contracts

**Method.**

- **Mutants** (`mutants.py`): each reference solution gets every single-token mutation of its body
  (operators, comparisons, constants ±1, `and`/`or`, …). A mutant is kept only if it passes the static
  checker and every specification contract, yet returns a **wrong answer silently** on at least one test.
  These are exactly the bugs the specification misses. Mutants exist on 37/48 training tasks (157 kept, max
  6 per task) and 16/24 test tasks (65 kept).
- **Contract score** (`harness.grade_contracts`): take the `ensures` lines the model wrote itself (not
  the specification's).
  - *Sound*: the reference solution still passes every test with those lines added.
  - *Kills*: the number of mutants they reject.
  - *Score* = sound × kills / n_mutants. A program with no contract of its own scores 0. On a task with
    no surviving mutant, any sound contract scores 1.
- **Reward v2** = 0.1 parse + 0.1 check + 0.6 × test fraction + 0.2 × contract score (the last term only
  counts if the program passes the static checker).
- **Prompt v2** adds one paragraph asking for precise `ensures` clauses and warning that a false contract
  is itself a bug. All else as in run 1: same seed, 400 steps, same memory guard rails.

**Prompt v2 alone costs accuracy.** Before RL it scores 29.2% greedy / 9.4% sampled on the test tasks
(prompt v1: 45.8% / 14.6%). The extra contracts are often false: only 46% of programs with their own
contracts are sound.

**Results (test tasks).**

| | greedy pass@1 | sampled pass@1 | programs with own contracts | of which sound | mutants killed | genuine bugs flagged | false alarms |
|---|---|---|---|---|---|---|---|
| Python | 91.7% | 78.6% | – | – | – | 32% (62/191) | – |
| Veri prompt v1, before RL | 45.8% | 14.6% | 31% | 47% | 3.3% | 52% (44/84) | 26 |
| Veri after run 1 (reward v1) | 75.0% | 74.5% | 0% | – | 0% | 13% (29/225) | 0 |
| Veri prompt v2, before RL | 29.2% | 9.4% | 37% | 46% | 1.9% | 61% (28/46) | 41 |
| **Veri after run 2 (reward v2)** | **62.5%** (15/24) | **63.5%** | **71%** | **100%** | **0%** | 53% (122/229) | 0 |

(Contract columns: sampled programs. On the training tasks after run 2: 95.8% / 95.6% pass@1, own
contracts in 69% of programs, all sound, 0 mutants killed, 17% of genuine bugs flagged.)

![contracts](figures/contracts.png)

**Run 2 learned to look like it writes contracts, not to write useful ones.**

- **The contracts are vacuous.** The most frequent "own" clauses on the test tasks are restated
  preconditions, e.g. `ensures n >= 0`, `ensures n >= 1`, `ensures 0 <= n <= 1000`, and even
  `ensures True`. They are about the inputs, so they are always sound and never reject a wrong
  result. The model often *replaces* the specification's `requires` by such an `ensures`: only 72/216
  programs keep every specification contract. The grader re-injects the specification anyway, so this
  costs nothing.
- **Why this is what the reward pays for.** A sound contract scores 1 on the 11/48 training tasks with no
  mutant, and 0 elsewhere unless it kills one. Over training, the mean contract score per completion
  stayed flat at about 0.2 (0.18 over the first 20 steps, 0.21 over the last 20). That is the share of
  mutant-free tasks (11/48 ≈ 0.23). On the tasks with mutants, the base model kills a mutant in about
  2% of its programs, so a group of 8 completions almost never contains one. GRPO only learns from
  differences inside a group, so it never got a signal to write stronger contracts.
- **The 53% "flagged" is not the model's doing.** Every `ensures_violation` in the run-2 test programs
  comes from a specification clause: 27 from `min_index`, 9 from `longest_increasing_run`, 4 from
  `count_divisors`, the rest from `nth_smallest` and `sort_desc`. Bug detection depends mostly on
  *which tasks* the model gets wrong and how strong their specification is. Run 1 failed on tasks with
  weak specifications (`reverse_list`, `rotate_left`); run 2 failed more on tasks with strong ones
  (`min_index`, 75 failing test runs). So the "flagged" metric should be read per task, not as a single
  average.
- **Accuracy:** 62.5% vs 75.0% for run 1 (3 tasks out of 24). The causes cannot be separated with one
  seed: the weaker starting prompt, the lower weight on tests (0.6 vs 0.7), and noise.

**Training (run 2).**

![reward curve run 2](figures/reward_curve_v2.png)

| | value |
|---|---|
| duration | **96.5 min**, 400 steps; mean 14.5 s per step (about 24 s early on) |
| peak VRAM (PyTorch) | **8.0 GB reserved** (7.8 GB allocated), same cap as run 1; no incident |
| mean reward (max 1.0) | 0.42 over the first 20 steps → 0.83 over the last 20 |
| programs passing all tests | 39% → 95% |
| contract score per completion | 0.18 → 0.21 (flat) |
| mutant kill rate of own contracts | a few % in the first ~20 steps, then 0 |

The "own contracts per program" curve is noisy: it is logged per step on a few completions only. It
stays high until about step 140, drops near 0 around steps 190–300, then climbs back (0.875 at the
last step). The final evaluation measures 0.69–0.77. One reading: the policy first tried contracts, lost
them when unsound ones cost test reward, then found that sound but vacuous ones are free. The unsound
share falls from 44% at step 0 to 0 by step 50.

![VRAM and time run 2](figures/vram_time_v2.png)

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

1. **Fix the contract reward (tried in run 2, hacked).** Concretely:
   - give no contract reward on tasks without mutants (or generate mutants for every task);
   - only count `ensures` clauses that mention `result`;
   - make the signal denser. Score a contract on many (input, wrong output) pairs, the outputs of every
     mutant on every test, instead of a whole-mutant kill. Partial credit then exists even when no mutant
     is fully rejected.
   - Seed the behaviour before RL so that GRPO groups contain good contracts at all. Options: a few
     in-prompt examples of strong postconditions, or a short supervised warm-up on reference contracts.
   This remains the most important change for the thesis.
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
# run 2 (contract reward)
python mutants.py                          # -> data/mutants.json
python evaluate.py --langs veri --split test --tag base_p2 --ask_contracts
python train_grpo.py --reward v2 --ask_contracts --out runs/grpo_v2 --max_steps 400 --time_limit_min 100
python evaluate.py --langs veri --split test --adapter runs/grpo_v2/final --tag rl2 --ask_contracts
python analysis.py base_veri_test rl_veri_test base_p2_veri_test rl2_veri_test base_py_test && python plots.py
```
