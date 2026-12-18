# Veri v2: the compiler summarises, the model reads

**Date:** 2026-12-16 (phase C added 2026-12-18). Code: tag `v2` of this repository (phase C: tag `v2.1`) (`REPORT_V0.md` and `REPORT_V1.md` are unchanged).
All numbers are measured on the frozen v1 test set (55 tasks) unless stated; nothing is projected. Intervals
are 95% bootstrap intervals over tasks (10,000 resamples), as in v1.

**The idea ("vision 2").** Runs 2 to 4 asked the model to write its own contracts, and only about 37% of
them were sound. v2 reverses the roles: the **compiler** derives guaranteed-true facts about each function
(what it can return, which run-time errors it can raise, and whether it meets its specification), and the
model only has to read them. Example, from the analyser:

```
abs_diff(a: int, b: int) -> int
  result: int in [0, +inf)
  run-time errors: none possible
```

**Results in brief:**

1. **A sound analyser exists and is cheap.** `python veri.py summarize file.veri` summarises every function
   (symbolic execution with Z3, loop invariants by Houdini, widening for list element intervals). Over every
   test of the 164 reference solutions and of about 5,600 saved generations that compile (**63,380
   concrete runs**), every result and every error lies inside its summary: **0 violations**, after fixing
   the two soundness bugs this test found. Analysis time: median 0.3 s, mean 2.6 s per program.
2. **Static spec check on generated programs (no test run needed).** On correct programs it never refutes
   (**0 of 962**) and proves the full specification for **42–55%** of them. On wrong programs that compile it
   finds a confirmed failing input for **46–64%** (run 1: 45.8% [23.7, 67.9]); with a strong specification
   that rises to **74–100%**.
3. **But it is not stronger than the tests.** Run-time checks on the task's tests flag 52–72% of the same
   wrong programs, and the static check catches **1 of 166** silent bugs that the tests missed. Its value
   is a failing input found *without* tests, not bugs the tests cannot find.
4. **The limit the user predicted, measured.** On weak specifications **18–44%** of the wrong programs are
   PROVED: the summary is true but too coarse (a `reverse_list` that copies its input gets
   `len(result) == len(xs)`, exactly as a correct one). On strong specifications this never happens (0%).
5. **Phase B: neither model uses the feedback.** One revision round with the compiler summary changes
   pass@1 by **+0.2 [−0.4, +0.9]** points for run 1 (sampled, vs the initial programs), and by **−1.4
   [−3.6, +0.7]** against execution feedback for the base model. The run 1 adapter repeats its program in
   91–99% of revisions whatever the feedback; among programs that compile but are wrong, run 1 fixes **0 of
   131** with any feedback and the base model **1 of 39** with the summary. The bottleneck is the model's
   ability to revise, not the information.
6. **Phase C: a PROVED bonus does not help (added 2026-12-18).** Run 5 (90 minutes of GRPO from run 1 with
   +0.1 when the compiler proves the specification) leaves the share of test programs that are correct and
   proved unchanged (29.5% → 29.1%) and does not improve test pass@1 (greedy −1.8 [−14.5, +10.9], sampled
   −6.6 [−17.7, +5.0]), while train pass@1 rises by 10 points. Wrong-but-PROVED programs fall on the test set
   (32.8% → 16.8%; 0% on strong specifications) but rise during training. No control run (section 5).

## 1. The analyser (`veri_summary.py`, `veri.py summarize`)

**What it computes**, per function, for the body only (contracts are not assumed, except the `requires`
of the specification):

- the possible results: an interval for `int`, the possible values for `bool`, a length interval and an
  element interval for `list[int]`, and simple proven relations to the parameters (`result <= len(xs)`,
  `len(result) == len(xs)`, `result >= a`, ...);
- every possible run-time error with the condition that triggers it and an example input: division by
  zero, index out of range, negative slice bound, `min`/`max` of an empty list, `range` step 0, a callee's
  `requires` or `ensures`, `assert`. Each example is run on the interpreter, and the summary says whether
  the error is **confirmed** on that input;
- the spec check against a set of `ensures` clauses: **PROVED** (every return path satisfies every clause
  and no run-time error is possible), **REFUTED** (Z3 found an input from the summary that violates a
  clause *and a concrete run on that input fails*), or **UNKNOWN**. Because a REFUTED verdict needs a
  confirmed failing input, a correct program can only be refuted if its tests missed a real bug.

**How.** The body is executed symbolically with Z3 (ints, bools, and sequences for `list[int]`); branches
are merged with if-then-else terms, so code without loops is analysed exactly. For a loop, every variable it
modifies is replaced by a fresh symbol constrained by candidate invariants (bounds against constants, other
variables, list lengths and the iteration count). A candidate is kept only if it holds on entry and is
preserved by one iteration (Houdini); a dropped candidate is a bound widened to infinity. Element intervals
of lists built in a loop are joined and widened to infinity after two rounds. Comprehensions and `all`/`any`
become quantified formulas; helpers are inlined; recursive calls return a fresh value and make every error
their callee can raise possible. Documented limits, not modelled: overflow above 10^30, the execution budget,
recursion depth, `range` above 100,000 elements; results describe runs that terminate. About 1,350 lines.

**Soundness test** (`static_eval.py`, `test_summary.py`). For every test of every program, the body is run
on the interpreter and the outcome must lie inside the summary: the result inside the intervals and the
relations, the (inputs, result) pair accepted by the summary's Z3 relation, and any modelled error reported
at the same line with a condition satisfiable on those inputs.

| Programs | Analysed | Test runs checked | Violations | Z3 timeouts (inconclusive) |
|---|---|---|---|---|
| 164 reference solutions | 164 | 1,809 | **0** | 1 |
| v1 test set: base, run 1, run 3, run 4c (1,980 generations) | 1,432 that compile | 15,680 | **0** | 17 |
| training set: 7 saved evaluations (stress test) | 4,176 that compile | 45,891 | **0** | 33 |

Two bugs were found by this test and fixed before the measurements below:

1. an element interval computed on one branch was stored as a global fact (in `next_day`, `d + 1 <= 31`
   on one path became `d <= 30` everywhere); facts derived from intervals are now guarded by their path;
2. errors raised inside a recursive call were ignored (`coin_change_ways(5)` fails two calls deep with a
   `requires` violation: 85 runs in 12 programs); a call that is not analysed now makes every error of its
   callee possible.

One program in about 5,600 crashed Z3 itself (a segfault in `libz3`); each analysis now runs in its own
process, so a crash costs one program, reported as `crash`.

## 2. Phase A: the spec check on saved generations

Each program of the four models (1 greedy + 8 sampled per task, prompts as in v1) is analysed with the
specification's `requires` assumed and checked against its `ensures`. **Caught statically** = REFUTED, or a
possible run-time error confirmed on its example input. **Flagged at run time** = at least one task test
fails loudly (ensures violation or run-time error) rather than with a silent wrong answer.

![Phase A](figures/v2/static_check.png)

**Wrong programs that compile** (%, 95% CI, k / n):

| Model | Caught statically | of which REFUTED | Flagged at run time on the tests | Silent bugs caught statically | PROVED against the spec |
|---|---|---|---|---|---|
| Base | 64.1 [43.6, 82.0] (25/39) | 30.8 | 71.8 [52.8, 88.1] | 1/11 | 20.5 [5.7, 38.9] |
| Run 1 | 45.8 [23.7, 67.9] (60/131) | 42.0 | 51.9 [27.6, 75.4] | 0/63 | 32.8 [10.5, 56.3] |
| Run 3 | 55.7 [37.4, 73.9] (98/176) | 55.7 | 69.9 [52.1, 86.7] | 0/53 | 12.5 [2.2, 26.1] |
| Run 4c | 50.8 [29.6, 73.0] (63/124) | 41.9 | 68.5 [47.8, 86.7] | 0/39 | 21.0 [3.9, 40.3] |

**Correct programs** (%):

| Model | PROVED | UNKNOWN | REFUTED | A possible error is reported (none confirmed) |
|---|---|---|---|---|
| Base (64) | 42.2 [20.0, 63.5] | 56.2 | **0** | 9.4 |
| Run 1 (327) | 44.6 [29.4, 59.7] | 49.9 | **0** | 1.2 |
| Run 3 (261) | 55.2 [37.2, 72.0] | 41.0 | **0** | 2.7 |
| Run 4c (310) | 49.0 [33.1, 64.7] | 46.1 | **0** | 7.7 |

(The remainder are tasks without `ensures`.) The reference solutions of the 55 test tasks: 25 PROVED,
27 UNKNOWN, 0 REFUTED, 3 without `ensures`.

**By specification strength** (measured as in v1: strong = the wrong-output bank is empty):

| Model | Wrong, caught statically: strong / weak | Wrong but PROVED: strong / weak | Correct, PROVED: strong / weak |
|---|---|---|---|
| Base | 100 (12/12) / 48.1 (13/27) | 0 / 29.6 | 17.6 / 51.1 |
| Run 1 | 100 (33/33) / 27.6 (27/98) | 0 / 43.9 | 39.6 / 47.2 |
| Run 3 | 94.5 (52/55) / 38.0 (46/121) | 0 / 18.2 | 54.1 / 55.7 |
| Run 4c | 73.5 (25/34) / 42.2 (38/90) | 0 / 28.9 | 52.9 / 47.1 |

**Reading.**

- The static check is **reliable**: no correct program is refuted, every refutation comes with a real
  failing input, and with a strong specification no wrong program is ever proved. A PROVED verdict on a
  strong specification is a guarantee for every input (for runs that terminate) that no test suite gives.
- It is **not more sensitive than the tests** on this benchmark: almost everything it catches, the task's
  tests also flag at run time (Veri checks the specification at every call). The difference is that it
  needs no test: it produces the failing input itself.
- **Weak specifications** are where it is blind, as the user expected. The summaries are true but too
  coarse to tell a wrong program from a right one; a third of run 1's wrong programs are PROVED.
- UNKNOWN is common (41–56% of correct programs). In the examples inspected, the causes are loops whose
  invariant is outside the candidate templates (for example a running maximum) and `ensures` clauses that
  quantify over the whole list; this was not measured systematically.

Examples (run 1, test set; summaries as the model sees them):

```
rotate_left(xs: list[int], k: int) -> list[int]          # REFUTED: rotate_left([], 1) -> zero_division
  result: list[int], length in [0, +inf), elements in (-inf, +inf)
  always: len(result) >= len(xs)
  possible zero_division at line 2 ('%' by zero) when len(xs) == 0, e.g. xs=[], k=0
  possible index_error at line 5 (index out of range), e.g. xs=[], k=1      # not confirmed (see below)

reverse_list(xs: list[int]) -> list[int]                  # wrong (copies xs) but PROVED: weak spec
  result: list[int], length in [0, +inf), elements in (-inf, +inf)
  always: len(result) == len(xs)
  run-time errors: none possible
```

The second error of `rotate_left` shows a precision limit: the analysis continues past an earlier error on
the same input, so it can report later errors that cannot happen. They are marked unconfirmed (the concrete
run stops at the first error).

## 3. Phase B: the summary as feedback

**Protocol** (`phase_b.py`). The initial programs are the saved generations of the v1 test set (1 greedy
+ 8 sampled per task). Each one goes back to the same model, in the same conversation, with one feedback
message, and the model answers once. Greedy programs are revised greedily, sampled ones with T = 0.8.

- (a) no information ("check your function");
- (b) execution feedback: the program is run on the **examples shown in the task prompt** (not the hidden
  tests), with the wrong outputs and run-time errors;
- (c) the compiler: the summary above, plus the spec check (PROVED; REFUTED with the confirmed failing
  input and its error; or UNKNOWN);
- (d) b and c together.

Programs that do not compile get their compiler errors in b, c and d. Main model: the **run 1 adapter**
(the most accurate Veri model). Extra: the **base model**, added because run 1 turned out not to revise at
all. About 18 GPU minutes in total.

Some answers contain no code ("The function is already correct."). **Strict** grading counts them as
failures; **keep** grading keeps the initial program for them. Keep is the fair comparison; both are shown.

![Phase B](figures/v2/phase_b.png)

**pass@1 after one revision** (%, greedy / sampled):

| | Initial | (a) none | (b) examples | (c) compiler | (d) b + c |
|---|---|---|---|---|---|
| Run 1, keep | 63.6 / 66.4 | 63.6 / 66.6 | 63.6 / 66.8 | 63.6 / 66.6 | 63.6 / 65.9 |
| Run 1, strict | | 63.6 / 66.4 | 63.6 / 66.4 | 63.6 / 64.5 | 63.6 / 64.3 |
| Base, keep | 32.7 / 10.4 | 32.7 / 10.0 | 34.5 / 11.6 | 34.5 / 10.2 | 34.5 / 9.8 |
| Base, strict | | 5.5 / 6.4 | 27.3 / 9.1 | 34.5 / 8.6 | 34.5 / 8.2 |

**Paired differences** (keep grading, percentage points, sampled):

| | Run 1 | Base model |
|---|---|---|
| (c) − initial | +0.2 [−0.4, +0.9] | −0.2 [−1.8, +1.6] |
| (c) − (a) | 0.0 [−0.7, +0.7] | +0.2 [−1.8, +2.3] |
| (c) − (b) | −0.2 [−0.9, +0.4] | −1.4 [−3.6, +0.7] |
| (d) − (b) | −0.9 [−2.1, 0.0] | −1.8 [−3.6, 0.0] |

Greedy differences are 0.0 for run 1 in every arm and at most +1.8 [0.0, +5.5] for the base model.

**What the models do with the feedback** (keep grading; 495 programs per model):

| | Unchanged | Wrong → fixed | Correct → broken | Answers without code |
|---|---|---|---|---|
| Run 1: (a) / (b) / (c) / (d) | 491 / 464 / 471 / 464 | 1 / 2 / 2 / 2 of 168 | 0 / 0 / 1 / 4 of 327 | 1 / 11 / 11 / 13 |
| Base: (a) / (b) / (c) / (d) | 376 / 242 / 224 / 226 | 1 / 12 / 11 / 8 of 431 | 3 / 6 / 11 / 10 of 64 | 145 / 58 / 44 / 27 |

Among programs that **compile but are wrong** (where the summary is the only new information in c), run 1
fixes 0 of 131 in both b and c, and the base model fixes 0 of 39 with b and 1 of 39 with c; the base
model's other fixes are programs that did not compile, for which b, c and d give the same compiler errors.

**Reading.** This experiment does not measure the value of the summary, because neither model can revise:

- the run 1 adapter was trained by GRPO on single-turn prompts and almost always repeats its program;
- the base model rewrites more, but with any feedback it breaks about as many programs as it fixes.

Execution feedback and the compiler summary are statistically indistinguishable for both models. A fair
test of the idea needs a model that can revise (a larger model, or one trained on multi-turn repair).

## 4. Honest notes

- **Phase B uses the saved v1 generations as initial programs**, not new ones, so phases A and B analyse the
  same programs. Run 1 was trained with prompt v1 (no contract request); its programs rarely have own
  contracts, so the spec check is against the task's specification only.
- **"Wrong" follows the v1 grading** (specification plus the model's own contracts). For runs 3 and 4c a
  program can be wrong only because one of its own `ensures` is false; the static check does not look at
  own contracts, so it cannot catch those. This lowers their "caught statically" share.
- **The static check sees the same specification as the run-time check.** It cannot detect a bug that the
  specification allows; only the benchmark's tests catch those (the silent bugs column).
- **The analyser is new code.** The soundness test covers what the benchmark exercises; it is not a proof.
  Constructs it rejects (none occurred in these programs) are reported as `unsupported`, never as a verdict.
- **The GPU is shared**: an Ollama model was loaded on the same card during phase B. A watchdog stopped
  generation above 15 GB (it did once; that arm was re-run after unloading the Ollama model, as the user
  agreed).

## 5. Phase C: run 5, a bonus when the compiler proves the specification

*Added 2026-12-18.* Phases A and B left one question open: does a model trained to write code that the
analyser can **prove** keep its pass rate and gain guarantees? Run 5 tests it.

**Setup.** GRPO from the run 1 adapter, the same settings as run 1 (LoRA r32, 4 prompts × 8 completions per
step, lr 2e-5, temperature 0.9, prompt v1, the 109 v1 training tasks). Reward **v5** = v1's reward
(0.1 parse + 0.2 type check + 0.7 × share of tests passed) **+ 0.1 when the static check PROVES the task's
specification**. The verdict is computed for every completion that type-checks, one subprocess per program
(`static_eval.verdicts_isolated`, 10 s per program, 24 workers): a median step took 18.9 s. The run stopped at
its 90-minute budget after **256 steps** (about 9.5 passes over the training tasks). It is evaluated
exactly like run 1: greedy and 8 samples per task, then `static_eval.py` on the 495 test programs.

![Phase C](figures/v2/phase_c.png)

**Pass@1 (v1 test set, 55 tasks; paired bootstrap over tasks):**

| | run 1 | run 5 | run 5 − run 1 |
|---|---|---|---|
| test, greedy | 63.6 [50.9, 76.4] | 61.8 [49.1, 74.6] | **−1.8 [−14.5, +10.9]** |
| test, sampled | 66.4 [54.8, 77.0] | 59.8 [49.1, 70.7] | **−6.6 [−17.7, +5.0]** |
| train (109 tasks), greedy | 69.7 [60.6, 78.0] | 79.8 [71.6, 87.2] | +10.1 [+1.8, +18.4] |
| train, sampled | 68.2 [59.9, 76.3] | 79.4 [72.6, 85.5] | +11.1 [+3.8, +18.7] |

**Static verdicts (test set, 495 programs per run: greedy and 8 samples per task; shares over programs,
95% cluster-bootstrap intervals over tasks, paired differences). 16 tasks have a strong specification and
39 a weak one (definition in section 2).**

| | run 1 | run 5 | run 5 − run 1 |
|---|---|---|---|
| correct (all programs) | 66.1 [54.5, 77.0] | 60.0 [48.9, 70.9] | −6.1 [−17.4, +5.1] |
| correct **and** PROVED (all programs) | 29.5 [18.0, 41.4] | 29.1 [18.2, 41.0] | −0.4 [−8.3, +7.1] |
| PROVED, among correct | 44.6 [29.2, 60.2] (146/327) | 48.5 [31.9, 64.3] (144/297) | +3.8 [−7.6, +15.0] |
| — strong specification | 39.6 [13.6, 67.0] (44/111) | 59.3 [27.9, 86.4] (51/86) | **+19.7 [+7.1, +35.6]** |
| — weak specification | 47.2 [28.1, 66.0] (102/216) | 44.1 [25.2, 63.0] (93/211) | −3.1 [−18.6, +11.0] |
| correct and PROVED, strong spec (all programs) | 30.6 [11.1, 53.5] | 35.4 [13.9, 58.3] | +4.9 [0.0, +11.1] |
| correct, strong spec (all programs) | 77.1 [57.6, 93.8] | 59.7 [39.6, 79.2] | −17.4 [−37.5, +0.7] |
| **PROVED, among wrong** (reward hacking) | 32.8 [10.8, 56.4] (43/131) | 16.8 [3.9, 32.8] (27/161) | −16.1 [−36.0, +1.3] |
| — strong specification | 0.0 (0/33) | 0.0 (0/57) | 0.0 |
| — weak specification | 43.9 [14.9, 71.6] (43/98) | 26.0 [6.7, 48.5] (27/104) | −17.9 [−43.1, +4.9] |
| caught statically, among wrong | 45.8 [23.4, 68.3] | 58.4 [39.8, 75.2] | +12.6 [−8.8, +34.1] |

Contract coverage is not reported: with prompt v1 neither run writes its own contracts (result-clause
coverage 0.0 for both).

**What the numbers say.**

1. **No measurable gain where it matters.** The share of test programs that are both correct and proved
   is unchanged (29.5 → 29.1). Test pass@1 does not improve; the point estimates are lower (−1.8 greedy,
   −6.6 sampled) but both intervals include zero. On the training tasks pass@1 rises by about 10 points
   (interval excludes zero), so the extra 90 minutes fitted the training tasks without transferring.
2. **The one significant gain is narrow and partly composition.** Among correct programs on strong
   specifications, the PROVED share rises from 39.6% to 59.3% (+19.7 [+7.1, +35.6]); but fewer programs are
   correct there (77.1% → 59.7%, interval just touching zero), so the number of correct *and* proved
   programs barely moves (+4.9 [0.0, +11.1]). Across all tasks the PROVED share among correct programs moves
   by +3.8, inside the noise.
3. **No sign of reward hacking on the test set.** The bonus could have rewarded wrong programs that a weak
   specification cannot reject. On the test set the opposite happened: wrong-but-PROVED falls from 32.8% to
   16.8% of wrong programs (−16.1 [−36.0, +1.3]), and stays at 0% on strong specifications. **During
   training it did rise**: among training completions that fail their tests, the PROVED share goes from
   23.5% (first 32 steps) to 32.9% (last 64 steps), so the bonus was paid to some wrong programs. The
   test-set drop comes with a change of programs (point 4), not with a better verifier.
4. **The model changed its style more than its correctness.** Run 5 replaced `for x in xs` loops by
   `while` loops with explicit indices: programs with a `while` loop go from 18% to 69%, programs with a
   `for` loop from 53% to 5%, mean length from 10.0 to 14.3 lines. This is not what the analyser rewards:
   among correct programs, `while` programs were proved 0% of the time for run 1 (0/71) and 21% for run 5
   (40/193), loop-free programs 99–100%. The PROVED share rises in places only because loop-free and
   strong-specification tasks weigh more among the correct programs. Per task the change is large in both
   directions: 15 tasks improve, 19 get worse, 21 are unchanged; 8 tasks lose 5 or more of their 9 correct
   programs (e.g. `move_zeros_end`: a correct filter-then-pad becomes an in-place two-pointer swap that loses
   the order) and 5 tasks gain 5 or more (e.g. `reverse_list`, `is_prime`). Sampling entropy, already low
   after run 1, falls from 0.023 to 0.0075: the 8 samples per task are nearly identical, which is why
   tasks flip as a block.

**Verdict.** A +0.1 PROVED bonus on top of the tests reward did not make the model write provable code: the
correct-and-proved share is unchanged and the test pass rate did not improve. The bonus is safe on strong
specifications (no wrong program is ever proved) and, on this test set, did not increase reward hacking on
weak ones, but it was paid to wrong programs during training. A better use of the analyser is probably as a
**filter or a verifier at inference** (phase A: 0 false refutations, a failing input without running tests)
rather than as a training signal for a 1.5B model whose policy has already collapsed.

**Limits of this comparison.**

- **No control run.** Run 5 is run 1 plus 90 more minutes of GRPO; a run with the v1 reward only for the
  same 90 minutes would separate the effect of the bonus from the effect of more training. The style
  change and the train/test gap may come from the extra training alone. Not run, to stay within budget.
- **One seed, 55 test tasks.** Intervals are wide (±11–18 points on pass@1); an effect of a few points
  cannot be seen.
- **Aborted first attempt.** The first launch was stopped at step 8 by the VRAM watchdog when an Ollama
  model (gemma4:12b, about 11 GB) was loaded on the same GPU (`logs/run5_aborted.log`). After unloading it,
  run 5 was restarted from the run 1 adapter; nothing from the aborted attempt is used.
- **The bonus uses the 10-second per-program verdict;** the test-set analysis uses `static_eval.py`'s 60-second
  limit, so a few training verdicts may be UNKNOWN where the evaluation proves.

## 6. Reproduce

```bash
cd ~/llm-lang-v0 && . .venv/bin/activate      # z3-solver 5.5.0 added
python -m pytest -q test_veri.py test_summary.py
python veri.py summarize some_file.veri       # text; add --json out.json for JSON
python static_eval.py --refs --tags v1_base_veri_test v1_rl_veri_test v1_rl3_veri_test v1_rl4c_veri_test \
       --name v2_test                          # ~2 min on 24 cores -> results/static/v2_test.jsonl
python static_eval.py --tags base_veri_train rl_veri_train rl3_veri_train v1_rl4a_veri_train \
       v1_rl4b_veri_train v1_rl4c_veri_train v1_sft4_veri_train --name v2_train_stress
python static_report.py results/static/v2_test.jsonl              # -> results/v2_static_stats.json
bash run_phase_b.sh                                                # run 1 adapter, arms a-d
EXTRA="--init_tag v1_base_veri_test --adapter none --prefix v2base" bash run_phase_b.sh
python phase_b_report.py v2 v2base
python stats.py v2_init_veri_test v2_rev_a_veri_test ... v2_keep_d_veri_test   # see logs/stats_v2.txt
python stats.py v2base_init_veri_test ...                                       # see logs/stats_v2base.txt
python plots_v2.py                                                 # figures/v2/*.png
# phase C (run 5): GRPO with reward v5 from the run 1 adapter, then evaluation and static analysis
bash run5.sh                                  # ~90 min training + ~6 min eval + static check; see logs/run5.log
python evaluate.py --langs veri --split train --adapter runs/grpo/final --tag v1_rl   # run 1 on train
python stats.py --out=results/v2_phase_c_pass_test.json v2_rl5_veri_test v1_rl_veri_test v1_rl_veri_test:v2_rl5_veri_test
python stats.py --out=results/v2_phase_c_pass_train.json v2_rl5_veri_train v1_rl_veri_train v1_rl_veri_train:v2_rl5_veri_train
python phase_c_report.py                      # -> results/v2_phase_c.json
python plots_v2.py phase_c                    # -> figures/v2/phase_c.png
```
