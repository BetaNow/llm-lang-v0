# Veri v1: larger benchmark and run 4

**Date:** 2026-12-15. Code: tag `v1` of this repository (`REPORT_V0.md` is the v0 report, unchanged).
All numbers below are measured on the frozen v1 test set; nothing is projected. Intervals are 95% bootstrap
confidence intervals over tasks (10,000 resamples of the 55 test tasks; paired differences use the same
resamples for both models).

**Results in brief:**

1. **Benchmark v1: 164 tasks, 55 for test.** 92 new tasks were added to the 72 of v0 (v0 split kept), with
   the same build checks, and each new task is labelled with a strong or weak specification. On 55 test
   tasks the intervals are about ±12 points, so most of the differences reported in v0 (24 test tasks) are
   **not significant**.
2. **Re-evaluation.** Run 1 (tests-only reward) is still the most accurate Veri model:
   **63.6% [50.9, 76.4] greedy, 66.4% [55.0, 77.0] sampled**, against 70.9% [58.2, 81.8] / 68.6% [59.8, 76.8]
   for the same base model in Python (paired difference −7.3 [−18.2, +3.6] greedy, −2.3 [−11.6, +6.6]
   sampled: not significant). Run 3, the only v0 model with real contracts, is less accurate than run 1
   (sampled −13.9 [−25.7, −2.3]) and is the only v0 model whose own clauses reject wrong outputs
   (7.7% [1.8, 15.0], against 0 for run 1).
3. **Run 4 keeps the accuracy, not the contracts.** Three GRPO runs from a warm-up whose contracts the
   model wrote itself (filtered by machine) all reach run 1's accuracy, but the model stops writing
   contracts within about 40 steps in each of them:
   4a (reward v3) 65.5% [52.7, 78.2] / 66.8% [55.5, 78.2], 4b (reward v4, no double penalty)
   61.8% [49.1, 74.6] / 63.6% [51.8, 75.4], 4c (v4 + KL toward the warm-up) 63.6% [50.9, 76.4] /
   62.5% [51.4, 73.6], greedy / sampled; no difference with run 1 is significant. The share of test
   programs with an own clause on `result` goes from 27% after the warm-up to 2% (4a), 5% (4b) and
   10% (4c); the share of wrong outputs those clauses reject is 0.4%, 4.1% and 4.1%, below run 3 (7.7%).
4. **Why.** Writing a contract has a negative expected reward for this model. Only 37% of the warm-up
   model's own contracts are sound, and an unsound contract costs as much as the best sound one earns,
   so GRPO learns to write none. Removing the double penalty (run 4b) removed the unsound clauses but not the
   collapse; the KL term (run 4c) kept about three times as many useful clauses during training (15–18%
   of completions, against about 5%), but on the test set 30% of its contracts are unsound, giving 84 false alarms (0 for 4b, 81 for run 3).
5. **Verifiability.** Every genuine bug that a run 4 model flags on the test set is flagged by the task's
   specification, not by the model's clauses. The v0 conclusion stands: with this model size and budget,
   GRPO with a contract reward gives either run 1's accuracy (run 4) or contracts that catch bugs the
   specification misses (run 3: 49 test bug runs, at −14 points of sampled accuracy), not both.

## 1. Benchmark v1

### Construction

- **92 new tasks** in three files (`tasks_v1_arith.py` 30, `tasks_v1_cond.py` 36, `tasks_v1_list.py` 26),
  appended after the 72 v0 tasks so that the seeded random tests of the v0 tasks are unchanged.
- Each new task declares its intended specification strength: **strong** means the specification rejects
  every wrong output we can generate; **weak** means it does not (it states only properties of the result).
  The measured strength agrees with the declared one for all 92 tasks (`check_new_tasks.py`).
- **Same build checks as v0**: the Python and Veri references agree on every test, every contract holds,
  both references score 100% in the harness, and the 31 language tests pass.
- **Split**: the 48 v0 training tasks stay in train and the 24 v0 test tasks stay in test
  (`data/split_v0.json`). The new tasks are split stratified by category, one third to test (seed 1).
- **Mutants and the wrong-output bank** were regenerated (`mutants.py`); the v0 entries are identical.
- **The test set was frozen** in commit `b18c131` before any run 4 training.

| | train | test | total |
|---|---|---|---|
| tasks (v0 + new) | 109 (48 + 61) | 55 (24 + 31) | 164 |
| arithmetic / conditionals / lists | 33 / 31 / 45 | 17 / 15 / 23 | 50 / 46 / 68 |
| strong specification (measured) | 32 | 16 | 48 |
| tests | 1,201 | 608 | 1,809 |
| wrong-output bank (task, wrong output) pairs | 1,660 | 843 | 2,503 |

A specification is **measured strong** when its wrong-output bank is empty: it rejects every output of
every mutant and every perturbed correct output. 39 of the 55 test tasks have a non-empty bank; only
those can reward or measure the model's own postconditions.

### Known weaknesses of the benchmark

- **Specifications that give the answer away.** 9 tasks (5 in test: `sum_to`, `intervals_overlap`,
  `overlap_length`, `rps_winner`, `knight_move`) have a clause `ensures result == <expression>` with no
  `result` on the right: the model can return that expression. They are reported as the
  `spec_gives_answer` subset. Trained models score 80–100% on them; Python and Veri cannot be
  compared fairly on them, because the Python prompt states the constraint in words.
- **Few tests on some tasks**: the minimum is 8 tests (`exactly_one`, train) and 9 (`rps_winner`, test)
  against 11–13 for most tasks, because their input domain is small.
- The new tasks were written by three agents in one session; they are short functions of the same kind
  as v0, not a sample of real code.

## 2. Re-evaluation of the v0 models on the v1 test set

Same settings as v0: greedy (1 sample) and sampled (T = 0.8, 8 samples per task, pass@1 = mean success
rate), max 512 new tokens, each adapter with the prompt version it was trained with.

![pass@1 with CIs](figures/v1/pass_at_1.png)

| Model (prompt) | Greedy pass@1 | Sampled pass@1 | Own clause on `result` | Wrong outputs rejected |
|---|---|---|---|---|
| Base, Python | 70.9 [58.2, 81.8] | 68.6 [59.8, 76.8] | – | – |
| Base, Veri (v1) | 32.7 [20.0, 45.5] | 10.4 [6.6, 14.8] | 2.3 | 0.2 [0.0, 0.7] |
| Base, Veri (v2) | 23.6 [12.7, 34.5] | 7.0 [4.5, 9.8] | 3.6 | 0.3 [0.0, 0.9] |
| Base, Veri (v3) | 25.4 [14.5, 36.4] | 9.6 [6.6, 12.7] | 5.2 | 0.4 [0.0, 1.1] |
| Run 1 (v1) | **63.6** [50.9, 76.4] | **66.4** [55.0, 77.0] | 0.0 | 0.0 |
| Run 2 (v2) | 50.9 [38.2, 63.6] | 49.1 [36.6, 61.4] | 0.0 | 0.0 |
| Warm-up v0, hand-written (v3) | 27.3 [16.4, 40.0] | 15.4 [10.4, 20.9] | 42.5 | 8.1 [4.3, 12.1] |
| Run 3 (v3) | 54.5 [41.8, 67.3] | 52.5 [40.7, 64.3] | 13.0 | **7.7** [1.8, 15.0] |
| Warm-up v1, self-generated (v3) | 27.3 [16.4, 40.0] | 12.7 [7.7, 18.4] | 27.3 | 5.7 [2.9, 9.0] |
| Run 4a (v3) | **65.5** [52.7, 78.2] | **66.8** [55.5, 78.2] | 2.1 | 0.4 [0.0, 1.4] |
| Run 4b (v3) | 61.8 [49.1, 74.6] | 63.6 [51.8, 75.4] | 5.0 | 4.1 [0.0, 10.0] |
| Run 4c (v3) | 63.6 [50.9, 76.4] | 62.5 [51.4, 73.6] | 10.2 | 4.1 [0.2, 9.8] |

pass@1 in %, 95% CI in brackets. The last two columns are over sampled programs, averaged per task:
the share of programs with at least one own clause that mentions `result`, and the share of the task's
wrong-output bank rejected by the program's own sound clauses (tasks with a non-empty bank only).

**Subsets** (greedy / sampled pass@1, %):

| Model | v0 tasks (24) | new tasks (31) | strong spec (16) | weak spec (39) | spec gives answer (5) |
|---|---|---|---|---|---|
| Base, Python | 91.7 / 83.9 | 54.8 / 56.9 | 68.8 / 65.6 | 71.8 / 69.9 | 100 / 77.5 |
| Base, Veri (v1) | 45.8 / 14.6 | 22.6 / 7.3 | 25.0 / 10.2 | 35.9 / 10.6 | 20.0 / 5.0 |
| Run 1 | 75.0 / 74.5 | 54.8 / 60.1 | 68.8 / 78.1 | 61.5 / 61.5 | 80.0 / 97.5 |
| Run 2 | 62.5 / 63.5 | 41.9 / 37.9 | 68.8 / 60.9 | 43.6 / 44.2 | 100 / 87.5 |
| Run 3 | 62.5 / 63.5 | 48.4 / 44.0 | 68.8 / 57.8 | 48.7 / 50.3 | 100 / 97.5 |
| Warm-up v1 | 45.8 / 18.8 | 12.9 / 8.1 | 18.8 / 17.2 | 30.8 / 10.9 | 20.0 / 20.0 |
| Run 4a | 75.0 / 76.0 | 58.1 / 59.7 | 68.8 / 74.2 | 64.1 / 63.8 | 80.0 / 87.5 |
| Run 4b | 75.0 / 77.6 | 51.6 / 52.8 | 75.0 / 75.0 | 56.4 / 59.0 | 100 / 100 |

The per-subset intervals are wide (for the v0 tasks about ±17 points); `results/v1_stats.json` has
them, and the run 4c subsets.

Notes:

- On the 24 v0 test tasks the Veri numbers reproduce `REPORT_V0.md` exactly (for run 1, 216/216
  generations are identical). Python sampled does not: 83.9% here against 78.6% in v0, with only 34/216
  identical generations, so sampling in the Python evaluation is not reproducible across runs (greedy is:
  91.7% both times). The two values are inside each other's intervals.
- The new tasks are harder than the v0 ones for every model (for example run 1: 54.8% greedy on new
  tasks, 75.0% on v0 tasks; Python: 54.8% and 91.7%). The Python advantage comes mostly from the v0 tasks.

**Paired differences** (same task resamples, percentage points):

| Comparison | Greedy | Sampled | Wrong outputs rejected |
|---|---|---|---|
| Run 1 − base Veri | +30.9 [+16.4, +45.5] | +55.9 [+45.9, +65.7] | −0.2 [−0.7, 0.0] |
| Run 1 − base Python | −7.3 [−18.2, +3.6] | −2.3 [−11.6, +6.6] | – |
| Run 3 − run 1 | −9.1 [−21.8, +3.6] | **−13.9 [−25.7, −2.3]** | **+7.7 [+2.0, +14.8]** |
| Run 4a − run 1 | +1.8 [−9.1, +12.7] | +0.4 [−8.4, +9.3] | +0.4 [0.0, +1.4] |
| Run 4b − run 1 | −1.8 [−16.4, +12.7] | −2.7 [−14.5, +9.1] | +4.1 [0.0, +9.6] |
| Run 4c − run 1 | 0.0 [−12.7, +12.7] | −3.9 [−14.8, +6.8] | **+4.1 [+0.2, +9.6]** |
| Run 4c − run 4b | +1.8 [−10.9, +14.5] | −1.1 [−11.4, +9.6] | 0.0 [−7.0, +7.3] |
| Run 4c − run 3 | +9.1 [−1.8, +20.0] | **+10.0 [+0.7, +19.3]** | −3.6 [−10.2, +3.0] |
| Run 4c − base Python | −7.3 [−18.2, +3.6] | −6.1 [−15.7, +3.2] | – |

Bold: the interval excludes 0. Only three accuracy differences between trained models are significant:
run 3 is below run 1 (sampled), and run 4c (and 4a, see run 4a − run 3 = +14.3 [+3.2, +25.9] sampled)
is above run 3. No trained Veri model is significantly different from Python.

## 3. Run 4: keeping the contracts

### What changed (one change at a time)

Run 3 lost most of its contracts during GRPO. Run 4 tests three fixes, one at a time:

1. **A warm-up whose contracts the model wrote itself** (`gen_warmup.py`), instead of 48 hand-written
   ones. All three run 4 variants start from it.
2. **No double penalty** (reward v4, run 4b). In reward v3 an unsound own clause made the program fail its
   tests (−0.6) *and* earned no contract reward. In v4 the tests are graded with the specification
   contracts only, and the contract term is: score_v3 if the model's own clauses are sound, **−1** if any
   is unsound, 0 if there are none (weight 0.2 as before). Reward v4 = 0.1 parse + 0.1 check +
   0.6 × tests + 0.2 × contract term.
3. **A KL term toward the warm-up** (run 4c, β = 0.1). With a LoRA adapter as the starting point, TRL 1.20
   copies the warm-up adapter as a frozen reference adapter, so the KL pulls toward the warm-up, not
   toward the base model.

| Run | Start | Reward | β | Steps in 90 min |
|---|---|---|---|---|
| 4a | self-generated warm-up | v3 | 0 | 255 |
| 4b | self-generated warm-up | v4 | 0 | 275 |
| 4c | self-generated warm-up | v4 | 0.1 | 220 |

Other settings as in v0 (LoRA r = 32 / alpha = 64, 4 tasks × 8 completions, lr 2e-5, T = 0.9, max 320
completion tokens, prompt v3), now on 109 training tasks, with a 90-minute limit per run.

### The self-generated warm-up

- **Bodies**: the run 1 adapter writes 8 programs per training task (T = 0.8); the first that passes all
  tests is kept. 62 of the 77 training tasks with a non-empty wrong-output bank got a body.
- **Contracts**: the base model (adapter off) proposes 16 contract blocks per task (T = 1.0, prompt v3 and
  its contract examples). Each candidate clause is kept only if it parses, holds on every test (sound),
  mentions `result`, and rejects part of the task's wrong-output bank (score_v3 > 0). The best clause is
  kept, plus one more if it raises the score; a task is kept if the score is at least 0.5.
- **Result**: 38 candidate clauses per task on average; 26 tasks had at least one sound, useful clause;
  **19 tasks were kept** (mean score_v3 0.85). Examples: `ensures result == len([x for x in xs if x == v])`
  (`count_occ`), `ensures result == sum([xs[i] * ys[i] for i in range(len(xs))])` (`dot_product`).
- 10 supervised steps (0.2 min, peak 6.05 GB, final loss 0.067). The warm-up model writes its own
  contracts in 68.5% of sampled test programs; 37% of those are sound (hand-written warm-up of v0: 79%
  and 39%). Its pass@1 is low (27.3% greedy, 12.7% sampled), as for the v0 warm-up: 10 steps on 19
  tasks shift the output format more than they teach.

### Results

![Run 4 training curves](figures/v1/run4_curves.png)

| | Warm-up v1 | Run 4a | Run 4b | Run 4c |
|---|---|---|---|---|
| test pass@1, greedy | 27.3 [16.4, 40.0] | 65.5 [52.7, 78.2] | 61.8 [49.1, 74.6] | 63.6 [50.9, 76.4] |
| test pass@1, sampled | 12.7 [7.7, 18.4] | 66.8 [55.5, 78.2] | 63.6 [51.8, 75.4] | 62.5 [51.4, 73.6] |
| train pass@1, greedy / sampled | 32.1 / 16.7 | 81.7 / 81.8 | 82.6 / 82.2 | 86.2 / 83.8 |
| sampled test programs with own contracts | 68.5% | 2.2% | 5.2% | 11.6% |
| … of which sound | 37% | 22% | 82% | 70% |
| wrong outputs rejected (per program) | 13.9% | 0.5% | 4.3% | 4.5% |
| useful own clauses during training, last 20 steps | – | 13% | 6% | 15% |
| unsound own clauses during training, first → last 20 steps | – | not logged | 13% → 0% | 10% → 0% |
| KL to the warm-up, mean per token (last step) | – | – | – | 0.038 |

The training curves tell the same story in all three runs. Reward and test pass rise together as in run 1
(about 0.42 → 0.75 mean reward, 36–42% → 80–84% of completions passing all tests). In the first 20 steps
the share of completions with a useful own clause drops from 5–13% to 0–3%. Without KL (4a, 4b) it stays
around 5% after that; with KL (4c) it climbs back to 11–18% from step 60 on. In 4b and 4c the unsound
clauses disappear within about 40 steps.

The clauses that survive are mostly **a second implementation** of the function, written as a
postcondition: `ensures result == [sum(xs[:i+1]) for i in range(len(xs))]` (`cumulative_sum`),
`ensures result == [max(xs[:i+1]) for i in range(len(xs))]` (`running_max`). Such a clause is a full
specification, but it only catches a bug when the body and the clause differ. Next come tautologies
(`ensures result == True or result == False`, sound, score 0) and a few wrong ones such as
`ensures result == xs + ys` written for `interleave`, which turn correct programs into failures.

On the training tasks used by the warm-up, run 4c writes a clause on `result` in 39% of sampled programs,
against 12% on the other training tasks and 10% on test (4a: 22 / 11 / 2%; 4b: 21 / 8 / 5%).

![Contracts](figures/v1/contracts.png)

### Why the contracts disappear

A rough expected-value argument fits the curves. At the start the model's own contracts are sound
37% of the time, and many sound ones restate the obvious (score_v3 = 0). With reward v4, a program with
contracts earns 0.2 × score_v3 when they are sound and loses 0.2 when one is unsound, so on average
if a sound clause scores 0.5 on average (an assumption: many score 0), writing a contract earns about
0.2 × (0.37 × 0.5 − 0.63) ≈ −0.09 against 0 for writing none, while the
tests term (0.6) does not depend on it. GRPO compares completions of the same prompt, so the completions
without contracts win, and the habit is gone before the model gets good enough at contracts for them to
pay. Reward v3 is worse: an unsound clause also fails the tests (the double penalty), which is why 4a
loses its contracts fastest.

The KL term changes the trade: dropping the habit now costs KL, so 4c keeps writing contracts on the
tasks where it knows a useful clause (the warm-up tasks, 39%) and learns new ones on a few others. It does
not make the model better at writing sound clauses on unseen tasks: on the test set 30% of its contracts
are unsound, and they cause 84 false alarms.

What would probably help, in order: a warm-up on many more tasks (the base model produced a sound, useful clause
for only 26 of the 77 eligible training tasks; 19 passed the 0.5 threshold), a smaller penalty for unsound clauses early in training
(a schedule), and a bigger model. Each needs more than the 2-hour budget of this phase.

## 4. Verifiability: are bugs flagged?

A **genuine bug run** is a (program, test) pair where the program is wrong. It is **flagged** if the
program fails loudly (an `ensures` violation, a runtime error or a timeout) rather than returning a wrong
value silently. Sampled programs, v1 test set:

| Model | Genuine bug runs | Flagged | False alarms | Flags from the model's own clauses |
|---|---|---|---|---|
| Base, Python | 874 | 21.2% (185) | – | – |
| Run 1 | 792 | 47.2% (374) | 4 | 0 |
| Run 3 | 984 | 63.6% (626) | 81 | 49 |
| Run 4a | 705 | 58.4% (412) | 9 | 0 |
| Run 4b | 832 | 54.7% (455) | 0 | 0 |
| Run 4c | 712 | 60.5% (431) | 84 | 0 |

A **false alarm** is a correct program that fails because of its own clause. For Python every failing
run counts: a Python program has no contracts, so it is flagged only by an exception or a timeout. The
Veri programs are flagged mostly by the task's specification, which the harness always enforces; this
is a property of the language, not of the training.

**Who flags the bugs** (`inspect_contracts.py`, `ensures` violations on genuine bug runs): on the test set,
all of them come from the task's specification clauses for runs 4a (272), 4b (346) and 4c (297). On the
training set the model's own clauses add 18 flags in 4b and 1 in 4c. Run 3 remains the only model whose
own clauses flag test bugs: 49 of its 577 `ensures` flags on the v1 test set (528 from the specification).

## 5. Cost

![VRAM and step time](figures/v1/run4_vram_time.png)

| Run | Steps in 90 min | Mean step | Peak VRAM reserved | Evaluation (test + train) |
|---|---|---|---|---|
| 4a | 255 | 21.2 s | 9.38 GB | 4.3 min |
| 4b | 275 | 19.7 s | 9.38 GB | 3.8 min |
| 4c | 220 | 24.6 s | 9.53 GB | 5.2 min |

The KL term costs one extra forward pass through the reference adapter: about 25% more time per step and
0.15 GB more memory. The step-time spike of run 4a around step 20 is unexplained (memory stayed flat). GRPO time of this
phase: 3 × 90 minutes plus about 13 minutes of evaluation, within the budget of at most 3 runs of about
2 hours each.

## 6. Honest notes

- **The warm-up is small and not fully self-made.** It covers 19 training tasks; the bodies come from the
  run 1 adapter (which knows Veri), only the contracts come from the base model. The model keeps writing
  contracts on those 19 tasks after GRPO (21–22% of sampled train programs in 4a and 4b) far more than on
  the others (8–11%): the warm-up teaches the clauses for its tasks, not the habit.
- **Averages.** `stats.py` averages per task first, then over tasks (what the intervals resample);
  `analysis.py` averages per program. The two can differ by a few points (for example run 3 rejection:
  7.7% per task, 8.3% per program).
- **One seed per run.** Each run 4 variant was trained once; the training-curve differences between
  variants are within what a different seed could produce.
- **Some own clauses are tautologies** (`ensures result == True or result == False` in 4b). They are sound
  and score 0, so reward v4 neither pays nor punishes them.
- **Giveaway specifications** inflate every trained model on 5 test tasks; the `spec_gives_answer`
  subset shows them separately.

## 7. Next steps

1. **Warm-up coverage first.** Generate contract candidates with a stronger model (or with the run 4c
   model, iteratively) to cover most of the 77 training tasks with a non-empty bank, not 19, then repeat
   run 4c. This is the cheapest test of the "the habit cannot be learned from 19 tasks" explanation.
2. **A penalty schedule.** Start reward v4 with a small penalty for unsound clauses (−0.25 instead of −1)
   and raise it over training, so the model is not pushed out of writing contracts before it can write
   sound ones.
3. **Several seeds.** With ±12-point intervals, comparisons between variants need 3 seeds each, or a
   larger test set (the benchmark generator can produce more tasks of the same kind).
4. **Python comparison on the same footing.** Give the Python model `assert` statements as its contract
   language, so both languages are compared on accuracy *and* on flagged bugs.

## 8. Reproduce

```bash
cd ~/llm-lang-v0 && . .venv/bin/activate
python tasks.py && python check_new_tasks.py   # benchmark v1 -> data/tasks.json (v0 split kept)
python mutants.py                              # mutants and wrong-output bank
python -m pytest -q test_veri.py && python harness.py
bash eval_v1.sh                                # base models and the v0 adapters on the v1 test set
bash run4.sh warmup                            # self-generated warm-up + evaluation
bash run4.sh grpo 4a v3 0
bash run4.sh grpo 4b v4 0
bash run4.sh grpo 4c v4 0.1
python stats.py v1_base_veri_test v1_base_py_test ... v1_rl4c_veri_test   # CIs -> results/v1_stats.json
python analysis.py v1_rl_veri_test v1_rl3_veri_test v1_rl4a_veri_test v1_rl4b_veri_test v1_rl4c_veri_test
python inspect_contracts.py v1_rl4c            # own clauses per task, and who flagged each bug
python plots_v1.py                             # figures/v1/*.png
```
