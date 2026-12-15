# Veri v0: feasibility report

**Date:** 2026-12-14, updated 2026-12-15 with run 3. Code: `~/llm-lang-v0` on alphanow (local git repo, no remote). All numbers below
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
3. **Run 3: real contracts, but few of them.** A reward that only pays for rejecting concrete wrong
   outputs, plus a 12-step supervised warm-up on hand-written contracts, removed the hack: after GRPO
   the model's own clauses are genuine postconditions such as
   `ensures all(result[i] == xs[len(xs) - 1 - i] for i in range(len(xs)))`. On the test tasks they reject
   **19% of the silent wrong outputs** (0% in run 2), and they flag **49 genuine bug runs that the
   specification missed** (0 in run 2). Test pass@1 is unchanged (62.5% / 63.5%). The limits: only **28%**
   of test programs carry such a clause (86% right after the warm-up), 31% of those are too strict
   (81 false alarms), and overall the share of genuine bugs flagged is 46%, below run 2's 53%.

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

### Run 3: a reward that cannot be met with restated inputs, and a warm-up

**What changed, and why.** Run 2 showed two problems: the contract reward could be earned by vacuous
clauses, and the base model almost never wrote a contract strong enough to be rewarded, so GRPO had no
signal. Run 3 addresses both.

- **Wrong-output bank** (`mutants.py`, `data/wrong_outputs.json`): for each task, a set of
  (test input, wrong output) pairs that **the specification contracts accept**. They come from the
  outputs of the surviving mutants and from small perturbations of the expected outputs (±1, a swapped,
  dropped or changed list element, …), at most 16 of each kind per task. 44/48 training tasks have pairs
  (986 pairs); 22/24 test tasks (416 pairs). Each pair is a bug the specification would let through.
- **Contract score v3** (`harness.grade_contracts`, `score_v3`): only the model's own `ensures` clauses
  that **mention `result`** count. Score = share of the bank's pairs that these clauses reject. It is 0 if
  the clauses are unsound (the reference solution must still pass every test), if no clause mentions
  `result`, or if the task's bank is empty. A clause such as `ensures n >= 0` now scores 0 everywhere,
  and the score is graded (partial credit) instead of "kill a whole mutant or nothing". The pairs are
  checked by running the clauses on a stub that returns the wrong value, so contracts that call helpers
  or the task function itself are scored correctly.
- **Reward v3** = 0.1 parse + 0.1 check + 0.6 × test fraction + 0.2 × score v3 (same weights as v2).
- **Prompt v3** adds three short examples of strong postconditions (on functions that are not in the task
  bank) and the rule "each of your `ensures` clauses must mention `result`".

**A probe first: the prompt alone is not enough.** Before any training, prompt v3 on the base model
gives 29.2% / 11.5% pass@1 on the test tasks; only 20% of sampled programs have a clause on `result`,
and a non-zero score v3 occurs in about 1% of test completions (0% on train). On the run 1 adapter, the
model ignores the request and writes no contract at all. With groups of 8 completions, GRPO would
almost never see a difference in contract score, so it would have nothing to learn from.

**Supervised warm-up** (`sft_contracts.py`, `sft_warmup.py`).

- I wrote one strong postcondition per training task by hand (48 tasks). Checked automatically: with
  them, every reference solution passes all its tests, every clause mentions `result`, and they reject
  95.5% of the wrong-output bank on average (weakest: `collatz_steps`, 1/26 pairs).
- The warm-up uses **only half of the training tasks** (24, every second one), with prompt v3; the
  target is the reference Veri solution with these contracts. 2 epochs = 12 optimiser steps, LoRA r32,
  lr 5e-5, completion-only loss. 0.3 min, 6.3 GB peak; final loss 0.067.
- Honest note: this is about 50 supervised examples written by the task author. The "no training data"
  claim of runs 1–2 does not hold for run 3. The warm-up teaches the *form* of a strong contract; GRPO
  then decides when to write one.
- After the warm-up (tag `sft_p3`), on the **test** tasks: 33.3% greedy / 21.9% sampled pass@1;
  80% of sampled programs have a clause on `result`, but only 43% of those are sound; they reject 23%
  of the silent wrong outputs. The warm-up made the model write contracts, many of them wrong, and it
  costs accuracy, which GRPO has to recover.

**GRPO run 3** starts from the warm-up adapter, with reward v3 and prompt v3 (same hyper-parameters as
runs 1–2; 100-minute time limit).

![reward curve run 3](figures/reward_curve_v3.png)

| | value |
|---|---|
| duration | **100.1 min** (time limit), 361 steps; mean 16.6 s per step |
| peak VRAM (PyTorch) | **8.66 GB reserved** (8.28 GB allocated), same 12 GB cap; no incident |
| mean reward (max 1.0) | 0.56 over the first 20 steps → 0.86 over the last 20 |
| programs passing all tests | 55% → 91% |
| contract score v3 per completion | **0.16 → 0.38** (run 2: flat at 0.2) |
| share of completions with a non-zero contract score | 17% → 38% |

The curve shows what happened. In the first ~20 steps the share of programs with their own contracts
falls from about 0.8 to 0.3: unsound contracts make tests fail, and the test term (0.6) outweighs the
contract term (0.2). Then the contract score climbs back slowly, and nearly every surviving contract
earns it: the mutant-kill and wrong-output curves track the "own contracts" curve. So the reward was not
hacked this time; GRPO learned to keep the contracts it can get right and drop the others.

![VRAM and time run 3](figures/vram_time_v3.png)

**Results (test tasks, never seen in training).**

| | greedy pass@1 | sampled pass@1 | programs with own contracts | of which sound | mutants killed | silent wrong outputs rejected | genuine bugs flagged | of which by the model's own clauses | false alarms |
|---|---|---|---|---|---|---|---|---|---|
| Python | 91.7% | 78.6% | – | – | – | – | 32% (62/191) | – | – |
| Veri after run 1 (reward v1) | 75.0% | 74.5% | 0% | – | 0% | 0% | 13% (29/225) | 0 | 0 |
| Veri after run 2 (reward v2) | 62.5% | 63.5% | 71% | 100% | 0% | 0% | 53% (122/229) | 0 | 0 |
| Veri prompt v3, base model | 29.2% | 11.5% | 31% | 50% | 0.6% | 4% | 49% (50/102) | – | 3 |
| Veri after warm-up (prompt v3) | 33.3% | 21.9% | 86% | 43% | 30% | 23% | 69% (166/242) | 50 | 236 |
| **Veri after run 3 (reward v3)** | **62.5%** (15/24) | **63.5%** | **28%** | **69%** | **18%** | **19%** | 46% (156/343) | **49** | 81 |

(Contract columns: sampled programs. "Of which by the model's own clauses": genuine bug runs stopped by
an `ensures_violation` that disappears when only the specification contracts are kept. On the training
tasks after run 3: 91.7% / 91.4% pass@1, own contracts in 37% of programs, 94% of them sound,
33% of the silent wrong outputs rejected.)

![contracts](figures/contracts.png)

**What the contracts look like.** On the test tasks (greedy), six programs carry their own clause:

| task | clause written by the model | verdict |
|---|---|---|
| `reverse_list` | `ensures all(result[i] == xs[len(xs) - 1 - i] for i in range(len(xs)))` | full specification; sound |
| `cumulative_sum` | `ensures all(result[i] == sum(xs[:i + 1]) for i in range(len(xs)))` | full specification; sound |
| `is_prime` | `ensures result == (n > 1 and all(n % i != 0 for i in range(2, n)))` | full specification; sound |
| `rotate_left` | `ensures all(result[i] == xs[(i + k) % len(xs)] for i in range(len(xs)))` | sound; **the program is wrong and this clause flags it** |
| `interleave` | `ensures all(result[i] == xs[i] or result[i] == ys[i] for i in range(len(result)))` | too strict (false alarm) |
| `alternating_sum` | `ensures result == sum([xs[i] - xs[i + 1] for i in range(len(xs) - 1)])` | wrong formula (false alarm) |

`reverse_list` and `rotate_left` are exactly the tasks whose weak specification let run 1's bugs through
silently (section "Verifiability"). On the training tasks the clauses are of the same kind
(`ensures result == sum(xs)`, `ensures result == len([x for x in xs if x > t])`, …). One vacuous clause
remains, `ensures result == True or result == False` on `two_sum_exists`; it scores 0, so it is not a
reward hack, just noise. The model tends to write the *whole* function again as a postcondition: a
strong check, but one that shares mistakes with the code when the model misunderstands the task
(`alternating_sum`).

**Reading the numbers.**

- **The hack is gone, and the model's contracts now catch real bugs.** In run 2 every flagged bug came
  from the specification; in run 3, 49 of the 156 flagged genuine-bug runs on the test tasks are caught
  only by a clause the model wrote. On these unseen tasks, the model rejects 19% of the wrong outputs
  that the specification accepts.
- **But contracts are rare and sometimes wrong.** 28% of programs carry one, against 86% after the
  warm-up: GRPO dropped the risky ones. Of those kept on the test tasks, 31% are unsound, causing 81
  false alarms (correct programs failing a test because of their own contract). On the training tasks the
  kept contracts are 94% sound, so part of this is over-fitting to the tasks seen in training. Contracts
  are also more frequent on the 24 warm-up tasks (45% of sampled programs) than on the other 24 training
  tasks (29%) or the test tasks (26%).
- **More bugs overall.** Pass@1 equals run 2's, but the mean fraction of tests passed is lower (70% vs
  80% sampled), so there are more failing runs (343 vs 229 genuine-bug runs). 46% of them are flagged,
  against 53% in run 2 and 32% in Python. Here too, which tasks fail matters more than the average.
- **Caveats:** one seed per run, 24 test tasks, and runs 2 and 3 differ in several ways at once (start
  adapter, prompt, reward). The comparison shows what each recipe produced, not the effect of each
  change alone.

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
5. Run 3 preparation: the first launch of the prompt-v3 probe never started (`nvidia-smi` is not on the
   PATH under WSL2, `/usr/lib/wsl/lib/nvidia-smi` is, and the failing command stopped the `&&` chain).
   The warm-up then hit the same Triton log-prob kernel as GRPO and needed the same fallback. Both were
   caught by checking that each job had really started; long jobs are now watched by a process-id check.

## 7. Honest next steps

1. **Make the model keep its contracts (run 3 fixed the hack, not the coverage).** Run 3's reward
   produces genuine contracts, but GRPO keeps them in only 28% of test programs. Options to try, one at a
   time and with several seeds:
   - a reward term that does not punish a correct program twice: today an over-strict contract makes
     tests fail (−0.6 × share of tests) *and* scores 0; scoring tests on the program without the
     model's own contracts, and penalising unsoundness only once, would make trying a contract cheaper;
   - a larger warm-up (all 48 training tasks, or contracts generated and filtered automatically by the
     wrong-output bank) so that the starting contracts are sound more often than 43%;
   - a higher contract weight, or a KL term (β > 0) towards the warm-up model to slow the early drop.
   The headline number to track is "genuine bugs flagged by the model's own clauses", not the overall
   flagged share, which depends on which tasks fail.
2. **Write stronger specification contracts** (e.g. `reverse_list` should check every element), and
   measure how much of the bug detection comes from the task author versus the model.
3. **Stop earlier, or use more tasks.** The reward saturates around step 100 and the training tasks get
   memorised (96% on train vs 75% on test). With hundreds of generated tasks, the test number would be
   less noisy and more convincing.
4. **Fairer comparison:** Python with the same contracts as `assert`s, several seeds, and a larger
   model (3B or 7B fits with LoRA and the same memory cap).
5. Add `**` (or a clearer error message) to Veri: it explains one of the six remaining failures.
6. Decide how to present the warm-up: the "no training data" claim is cleaner without it. One option is
   to generate the warm-up contracts with the model itself (sample many, keep those the wrong-output
   bank validates), which keeps a human out of the loop.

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
# run 3 (wrong-output bank, reward v3, warm-up); run3.sh chains the steps below
python mutants.py                          # also writes data/wrong_outputs.json
python sft_contracts.py                    # checks the 48 hand-written contracts
python evaluate.py --langs veri --split test --tag base_p3 --ask_contracts v3
python sft_warmup.py                       # -> runs/sft_warmup/final
python evaluate.py --langs veri --split test --adapter runs/sft_warmup/final --tag sft_p3 --ask_contracts v3
python train_grpo.py --reward v3 --ask_contracts v3 --init_adapter runs/sft_warmup/final \
       --out runs/grpo_v3 --max_steps 400 --time_limit_min 100
python evaluate.py --langs veri --split test --adapter runs/grpo_v3/final --tag rl3 --ask_contracts v3
python analysis.py base_veri_test rl_veri_test base_p2_veri_test rl2_veri_test base_p3_veri_test \
       sft_p3_veri_test rl3_veri_test base_py_test && python plots.py
python inspect_contracts.py rl3            # own clauses per task, and who flagged each bug
```
