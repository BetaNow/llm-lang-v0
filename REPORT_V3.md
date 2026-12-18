# Veri v3: the compiler at generation time

**Date:** 2026-12-18. Code: tag `v3` of this repository (`REPORT_V0.md` to `REPORT_V2.md` are unchanged).
All numbers are measured on the frozen v1 test set (55 tasks); nothing is projected. Intervals are 95% bootstrap
intervals over tasks (10,000 resamples); differences are paired (both sides on the same resampled tasks).
No model was trained for v3.

**The question.** v2 showed that Veri's static analyser is sound and never refutes a correct program, but that
it is useless as a training signal (run 5) and as revision feedback (phase B). v3 tests where else it can pay
off: **at generation time**. Step 1 uses it to **pick one program among 8 samples**. Step 2 puts the compiler
**inside the decoder**: the model can never emit a token after which its code can no longer become a valid
program (the original "no layer between the LLM and the machine" idea), and goes back when that constraint traps
it. Step 3 combines both.

**Results in brief:**

1. **Selection by the compiler alone works (step 1).** Ranking the 8 saved samples by their static verdict,
   with no execution and no test, raises pass@1 from **10.4 to 41.8** for the base model (+31.4 [+20.9, +42.0])
   and from **66.4 to 74.4** for run 1 (+8.0 [+3.2, +13.7]); every trained run gains 8–13 points, about
   two thirds of the way to the oracle pass@8. The gain comes from discarding programs that do not compile or
   are REFUTED (0% of them pass), not from preferring PROVED ones (77% of run 1's PROVED samples pass, 88% of
   its UNKNOWN ones).
2. **Against Python with the same information, Veri ties without execution and loses with it.** With static
   information only, run 1 + verifier is level with Python base (74.4 vs 70.5, +3.9 [−5.7, +12.8]). As soon as
   the candidates may be run on generated inputs, Python wins: run-time spec check + majority vote gives
   **87.5** in Python against **75.4** for the best run 1 rule (−12.0 [−22.9, −1.7]). Python's 8 samples are
   diverse (pass@8 96.4); run 1's are near copies of each other (pass@8 78.2), so there is less to choose from.
3. **A sound prefix checker exists (step 2).** `veri_prefix.py` decides, for any prefix of a code block,
   whether some continuation can still be a valid program, at three levels (syntax, + scope, + types). Over
   **every character prefix of 6,618 compiling programs** (164 reference solutions and every distinct compiling
   saved sample, v3 outputs included; 2.2 million prefixes per level): **0 false rejections**. Before their end,
   it rejects 84% (syntax) to 96% (types) of the earlier non-compiling samples. A check takes about 0.1 ms.
4. **Constrained decoding helps the base model a lot, but does not close the gap with Python.** With the
   type-level constraint and backtracking, the base model goes from **32.7 to 52.7** greedy (+20.0 [+10.9,
   +30.9]) and from **13.0 to 42.5** sampled (+29.5 [+22.3, +37.0]), and 92.5% of its samples compile (21%
   unconstrained); Python base is at 70.9 / 68.6 (gap still −18.2 greedy, −26.1 sampled). For run 1, which
   already compiles 93% of its programs, the gain is small: greedy +3.6 [0.0, +9.1], sampled +0.7 [−4.3, +6.4],
   99.5% compile. The cost is about 2× the unconstrained wall-clock per program.
5. **Backtracking is necessary, and the distortion is real.** Without it (section 3), **26% of the base model's
   constrained samples run into the 512-token limit**: the constraint accepts a prefix whose only valid
   continuations are very unlikely (for example a call `int(n)`, legal only if the program later defines a
   function named `int`), and the model then writes comments forever; run 1 even loses 3.2 points. Going back
   when the constraint keeps removing most of the model's probability, or keeps refusing the closing fence,
   brings the runaways down to 7.5% (+6.1 [0.0, +12.3] sampled pass@1 for the base model) and removes run 1's
   loss. But programs that the constraint had to correct pass less often than untouched ones (46% vs 64% of the
   compiling base programs at the types level): a forced program is a valid program, rarely a correct one.
6. **Combined (step 3), the base model with no RL matches run 1, and run 1 gets the best result without
   execution.** Constrained sampling keeps the base model's diversity (pass@8 76–80), so selection has more to
   work with: base + type constraint + static verdict reaches **63.0** with no execution (run 1 unconstrained:
   66.4, −3.3 [−16.0, +9.3]), and **74.2** with generated inputs (run 1 + the same rule: 75.4, −1.2 [−14.5,
   +11.8]). Run 1 + constraint + backtracking + static verdict reaches **76.6** (+6.1 [−2.7, +14.8] over Python
   base with the static rule). Once execution is allowed, Python base is still higher (87.5; run 1's best:
   −11.3 [−21.9, −1.5]).

## 1. Step 1: verifier-guided selection among 8 samples

**Setup.** For each model and task, the 8 sampled programs saved by `evaluate.py` (temperature 0.8) are the
candidates; `select_eval.py` picks one per task and the hidden tests grade the pick. Log-probabilities were not
saved, so ties are broken uniformly at random and the table reports the **exact expectation** over that choice
(the mean pass of the tied candidates). The rules may only use what exists at generation time:

| Information | Rule (Veri) | Python counterpart |
|---|---|---|
| none | random sample (= pass@1) | same |
| **static** | rank by the v2 static verdict: PROVED > UNKNOWN without possible error > possible (unconfirmed) run-time error > REFUTED or confirmed error > does not compile | the module runs and defines the function |
| static | drop non-compiling and REFUTED, then random | — |
| **generated inputs** | 16 inputs per task drawn from the parameter types and filtered by the task's `requires`, disjoint from every test input, **no expected outputs**: majority vote on the outputs; or static filter + no run-time error (contracts are checked at run time in Veri), then random or vote | spec contracts evaluated on the outputs (by the Veri interpreter) + no exception, then random or vote |
| **visible examples** | the 2–3 input/output pairs shown in the prompt (they are also among the graded tests), then the static rank | the same examples, then random |
| **oracle** | any of the 8 passes (pass@8) | same |

One task (`rps_winner`, 9 possible inputs, all in the tests) gets no generated input; there, voting is a tie.

![Step 1](figures/v3/selection.png)

**pass@1 after selection (all 55 tasks; in brackets the 95% interval, then the paired gain over a random
sample):**

| Model | random sample | static verdict | + generated inputs (static filter, no error, vote) | + visible examples | oracle pass@8 |
|---|---|---|---|---|---|
| Base | 10.4 [6.6, 14.5] | **41.8** [29.1, 55.0], +31.4 [+20.9, +42.0] | 44.1 [30.9, 56.8], +33.6 [+23.4, +44.1] | 43.6 | 45.5 |
| Run 1 | 66.4 [55.2, 77.0] | **74.4** [63.0, 84.8], +8.0 [+3.2, +13.7] | 75.4 [63.6, 86.4], +9.1 [+4.1, +14.8] | 77.7 | 78.2 |
| Run 3 | 52.5 [40.7, 64.5] | 63.9 [51.7, 76.2], +11.4 [+5.1, +18.6] | 67.3 [54.5, 80.0], +14.8 [+7.5, +22.7] | 69.1 | 69.1 |
| Run 4c | 62.5 [51.4, 73.6] | 75.2 [64.0, 86.1], +12.7 [+6.7, +19.7] | 76.1 [65.0, 87.1], +13.6 [+7.3, +20.9] | 78.2 | 78.2 |
| Run 5 | 59.8 [48.6, 70.5] | 70.7 [59.3, 81.5], +10.9 [+4.5, +18.1] | 74.7 [63.3, 85.2], +14.9 [+8.3, +22.1] | 75.7 | 78.2 |
| Python base | 68.6 [60.2, 77.0] | 70.5 [62.1, 78.9], +1.9 [+0.9, +3.0] | **87.5** [79.3, 94.6], +18.8 [+12.7, +25.7] | 88.6 | 96.4 |

All rules and the strong/weak split are in `results/v3_select.json`. Two details:

- **Majority vote alone is weak for trained Veri models** (run 1: +4.3 [+0.4, +8.6]) and strong for Python
  (+14.3 [+9.0, +20.1]): voting needs disagreement, and run 1's samples agree with each other, right or wrong.
- **Strong specifications gain most.** Run 1 static rank: 87.5 on the 16 strong-spec tasks (from 78.1), 69.0 on
  the 39 weak ones (from 61.5); a strong specification is what lets the analyser refute a wrong program.

**Which tier is a good pick?** Share of run 1's candidates that pass, by static tier: PROVED 77.4% (168),
UNKNOWN without possible error 88.3% (179), REFUTED or confirmed error 0% (52), does not compile 0% (34). The
other models show the same pattern. The selection gain is the **negative** signal (compile errors and
refutations, never wrong about a correct program, as in v2); PROVED is no better than UNKNOWN because a weak
specification is proved for wrong programs too (v2, section 2). "Drop invalid/REFUTED, then random" gives the
same numbers as the full ranking (run 1: 74.3 vs 74.4).

**Veri vs Python, same kind of information (paired over tasks, Veri − Python):**

| Veri model | random | static | generated inputs | visible examples | oracle |
|---|---|---|---|---|---|
| Run 1 | −2.3 [−11.4, +6.4] | **+3.9 [−5.7, +12.8]** | **−12.0 [−22.9, −1.7]** | −10.9 [−22.0, −0.5] | −18.2 [−29.1, −7.3] |
| Run 4c | −6.1 [−15.9, +3.4] | +4.7 [−4.9, +14.2] | −11.3 [−22.1, −1.2] | −10.5 [−21.4, −0.2] | −18.2 [−29.1, −7.3] |
| Base | −58.2 [−65.9, −50.7] | −28.7 [−40.1, −17.8] | −43.4 [−56.2, −31.0] | −45.0 [−57.8, −32.3] | −50.9 [−63.6, −38.2] |

## 2. Step 2: an incremental prefix checker

**Design (`veri_prefix.py`).** `viable(code, level)` answers: can this prefix of a code block still be completed
into a program that passes the checks of `level`? `complete_ok(code, level, task)` checks a finished program.

- **Why not a grammar engine.** Veri is indentation-sensitive (INDENT/DEDENT tokens) and its validity depends on
  scopes and types, which a context-free grammar engine (xgrammar, outlines) cannot express; a CFG would also
  duplicate the parser. Instead, the checker **reuses Veri's own tokenizer, recursive-descent parser and type
  checker** on prefixes, so the constraint and the compiler cannot disagree.
- **Syntax.** The prefix is tokenised like `veri.tokenize`, except that the unfinished last line gets no NEWLINE
  and no closing DEDENT, a last line of spaces is ignored (its indentation is not known yet), and a token that
  touches the end of the text may still grow: every form it can take is tried (`ret` → `return`, `i` → `int`,
  `<` → `<=`, `/` → `//`, a keyword → a longer name). The token list ends with an END token; Veri's parser runs on
  it, and the first time it looks at END the prefix is viable. A parse error before END is final, because the
  parser decides on the current token only.
- **Scope and types.** The complete statements (with `pass` under a block header that has no body yet) go
  through Veri's checker; errors that more code can still repair are ignored (a call to a function not defined
  yet, a missing return). For the unfinished statement, a probe statement inserted at its position reads the
  variables in scope from the checker; a name used outside brackets must be one of them (inside brackets it may
  be a comprehension variable bound later, so it is checked when the brackets close), and `let`/`for` must not
  re-declare one. A statement that starts with a name is always an assignment or `.append` in Veri, so that name
  must be a visible variable, checked even while it is still being typed. The scope level keeps name errors and
  argument counts; the types level keeps every checker error. At the end, scope requires every called function to
  exist and the task's function to be defined; types requires the program to compile exactly as `grade_veri`
  compiles it (task signature, specification contracts).
- **Soundness first.** Whenever the checker cannot be sure, it accepts.

**Soundness test (`test_prefix.py`).** Every character prefix (a superset of every token prefix) of every
reference solution (164) and of every distinct saved Veri sample that compiles (6,454 more, from all runs and
prompts, the constrained outputs of sections 3 and 3b included), at each of the three levels, plus the end check on the
whole program: **0 false rejections over 2.2 million prefixes per level** (`results/v3_prefix_test.json`). The
same test before the v3 runs (4,638 programs, 1.47 million prefixes) also gave 0. During development the test caught two soundness bugs (a partial `i`
that may still become the type `int`; a partial name compared against a synthetic form instead of its raw text),
and a smoke run showed a third flaw that caused dead ends (a keyword accepted at a place where only a longer name
parses); all three were fixed before any measurement.

**Power.** On the 4,736 distinct samples saved before v3 that do not compile, the checker rejects 4,023 (85%)
at the syntax level, 4,503 (95%) with scope and all 4,736 with types (by construction at the end); 84%, 92% and
96% of them **before the end of the program**, at a median of a third of the way through. (With the v3 outputs
added, 6,285 non-compiling programs: 73%, 86% and 90% before the end; the constrained programs cut by the token
limit are viable prefixes by construction, so only the end check rejects them.)

## 3. Step 2: constrained decoding

This section's decoder never takes a token back (HF `generate` with a logits processor); section 3b adds
backtracking.

**Setup (`constrained.py`).** The answer is prefilled with ```` ```veri ```` so that every generated token is
code until the closing fence. At each step, for each sequence, the processor draws a token exactly as
unconstrained decoding would (temperature 0.8 over the logits after Qwen's repetition penalty 1.1, as in
`evaluate.py`; argmax for greedy) and asks the checker whether code + token is still viable; if not, it removes
that token and draws again (greedy: takes the next best). Only drawn candidates are checked, never the 151k-token
vocabulary (after 64 rejected draws, the 2,048 most likely tokens are scanned in order; if none is viable, the
sequence stops: a dead end). The closing fence and end-of-sequence are allowed only once the code is a finished
valid program at that level. Level **none** runs the same loop with every candidate accepted; it reproduces the
saved `evaluate.py` results exactly for greedy decoding (base 32.7, run 1 63.6), which validates the pipeline.
Models: the base model and the run 1 adapter; greedy and 8 samples per task; 512 new tokens at most.

![Step 2](figures/v3/constrained.png)

**pass@1 (paired difference against level none):**

| Model | Level | greedy | vs none | sampled | vs none | sampled programs that compile | hit the token limit |
|---|---|---|---|---|---|---|---|
| Base | none | 32.7 [20.0, 45.5] | | 13.0 [8.9, 17.5] | | 21% | 1% |
| Base | syntax | 43.6 [30.9, 56.4] | +10.9 [+3.6, +20.0] | 26.1 [19.6, 33.2] | +13.2 [+7.5, +19.3] | 46% | 11% |
| Base | + scope | 47.3 [34.5, 60.0] | +14.5 [+5.5, +23.6] | 35.4 [27.5, 43.9] | +22.5 [+16.6, +28.6] | 70% | 21% |
| Base | + types | **49.1** [36.4, 61.8] | **+16.4 [+7.3, +27.3]** | **36.4** [28.4, 44.8] | **+23.4 [+17.1, +30.0]** | 73% | 26% |
| Run 1 | none | 63.6 [50.9, 76.4] | | 65.9 [54.5, 76.6] | | 93% | 0% |
| Run 1 | syntax | 63.6 | 0.0 | 64.8 [53.6, 75.2] | −1.1 [−3.9, +1.4] | 95% | 0.5% |
| Run 1 | + scope | 63.6 | 0.0 | 62.7 [51.4, 73.9] | −3.2 [−6.6, 0.0] | 94% | 6% |
| Run 1 | + types | 63.6 | 0.0 | 62.7 [51.4, 73.9] | −3.2 [−6.6, 0.0] | 94% | 6% |
| Python base | — | 70.9 [58.2, 81.8] | | 68.6 [60.2, 77.0] | | | |

For run 1 the scope and types levels produce identical programs: no type error ever needed a correction.

**Errors.** For the base model (sampled), the first error of unconstrained programs is a parse error in 72% of
them; with the types constraint, 10% end with a parse error, 11% with a name error, 4% with a missing return and
3% with a type error, all of them programs cut by the token limit or a dead end (a constrained program that
finishes always compiles).

**How often the constraint intervenes.** Base, sampled: 72% (syntax) to 84% (types) of programs have at least
one step where the model's own first choice was rejected; 5.4 to 8.4 such steps per program, 3–4% of the
tokens. Run 1: 7–8% of programs, about 1% of the tokens.

**Distortion.** A corrected program is a worse program: at the types level, 46% of the base model's compiling
programs that needed a correction pass their tests, against 64% of those that needed none (60.6% of the
unconstrained compiling programs pass). Programs also get longer (133 → 226 tokens on average). Most of the
loss is in **runaway samples that hit the 512-token limit** (base, types: 26%; run 1, scope: 6%, which explains
its −3.2): the prefix is still viable but every valid continuation is very unlikely, so the model fills the code
with comments (`#endif` repeated, or prose), or grows one identifier without end. Example: `int(n)` is accepted
because a function named `int` could be defined later, and the fence can then never be closed. The checker is
right (the prefix is viable); the decoder has no way back. Dead ends with no viable candidate are rare (≤1%).

**Cost.** Wall-clock per program, batched on the RTX 5080 (32 sequences per batch): base 0.30 s unconstrained,
0.44–0.51 s constrained (×1.5–1.7 sampled, ×1.4–2.0 greedy); run 1 ×1.0–1.9. The checker itself takes
0.05–0.12 s per program; the rest of the overhead comes from longer outputs.

## 3b. Backtracking

Section 3's decoder never takes a token back, so a viable but hopeless prefix is lost. `backtrack.py` adds
backtracking (`constrained.py --backtrack 8`).

**Mechanism.** HF `generate` cannot rewind a sequence, so this is a hand-written batched decoding loop over the
KV cache. To go back, a row's cache columns for the removed tokens are hidden in the attention mask and its last
kept token is fed again, which gives the exact next-token distribution of the shorter prefix (positions are
counted over visible tokens). The token that started the abandoned path is banned at that position. Each program
may go back at most 8 times.

**When and where.** A row goes back (1) at a dead end; (2) when the constraint has removed, in total, 2.5 units of
the model's probability over the last 16 tokens; or (3) when the closing fence or end-of-sequence has been
refused 3 times while no new line of code was written (the model is filling the block with comments). If the
end was refused and the code parses, it goes back to the first line with a final checker error (for example the
line that calls `int(n)`); otherwise to the start of the current code line, one more line each time it is
trapped again without progress. The `def` line is never removed.

**Check of the loop.** Without a constraint, the hand-written loop reproduces `generate`'s greedy programs
exactly: **55/55 identical** for both models. Its sampled pass@1 (12.3 and 64.5) differs from section 3's
(13.0 and 65.9) by sampling noise only (−0.7 [−4.1, +2.7] and −1.4 [−5.0, +2.3]): the random draws are taken in
a different order.

**pass@1 with backtracking (paired against the same level without backtracking, and against level none):**

| Model | Level + backtracking | greedy | vs no backtracking | sampled | vs no backtracking | vs none | sampled programs that compile | hit the token limit |
|---|---|---|---|---|---|---|---|---|
| Base | syntax | 45.5 [32.7, 58.2] | +1.8 [0.0, +5.5] | 24.8 [17.7, 32.0] | −1.4 [−6.8, +4.1] | +11.8 [+6.1, +17.7] | 52% | 2% |
| Base | + scope | 50.9 [38.2, 63.6] | +3.6 [0.0, +9.1] | 39.8 [31.8, 47.9] | +4.3 [−1.4, +10.0] | +26.8 [+20.7, +33.2] | 84% | 4% |
| Base | + types | **52.7** [40.0, 65.5] | +3.6 [0.0, +9.1] | **42.5** [33.6, 51.6] | **+6.1 [0.0, +12.3]** | **+29.5 [+22.3, +37.0]** | **92.5%** | 7.5% |
| Run 1 | syntax | 63.6 [50.9, 76.4] | 0.0 | 67.3 [56.1, 77.7] | +2.5 [−0.2, +5.7] | +1.4 [−2.1, +4.5] | 95% | 0% |
| Run 1 | + scope / + types | **67.3** [54.5, 78.2] | **+3.6 [0.0, +9.1]** | **66.6** [55.5, 77.3] | +3.9 [−0.2, +9.1] | +0.7 [−4.3, +6.4] | **99.5%** | 0.5% |

(For run 1, scope and types again give identical programs. Against Python base: base + types + backtracking
−18.2 [−34.5, −1.8] greedy and −26.1 [−33.9, −18.6] sampled; run 1 −3.6 [−14.5, +7.3] and −2.1 [−11.1, +6.4].)

- **Runaways mostly gone.** Base + types: samples that hit the token limit fall from 26% to 7.5%, and the share
  that compiles rises from 73% to 92.5%. The remaining runaways are the model degenerating on its own (the same
  `ensures` line repeated, long chains of `assert`), not constraint traps: they trigger no backtrack.
- **Run 1 no longer loses.** The −3.2 of section 3 becomes +0.7 against level none (sampled), greedy gains +3.6
  (2 more tasks solved), and 99.5% of the sampled programs compile (93% unconstrained).
- **Usage.** Base, types, sampled: 27% of the programs go back at least once, 0.59 times on average, discarding
  25 tokens per program; run 1: 6% of the programs, 0.13 times.
- **Rescued programs are weak programs.** Among the base model's compiling samples, 45.9% pass with backtracking
  (407 programs) against 50.0% without (320): the 87 extra programs that now compile pass less often than the
  others. Backtracking turns failures to compile into programs, not into correct programs.
- **Cost.** Wall-clock per program ×2.0 (base, sampled) and ×1.6 (run 1) against unconstrained decoding; the
  checker itself stays at 0.03–0.10 s per program.

## 4. Step 3: constrained sampling + selection

The 8 constrained samples of each level go through the v2 static analyser (`static_eval.py`; 0 soundness
violations over 31,977 + 34,572 more concrete runs, without and with backtracking; three Z3 segfaults, each
isolated in its own process) and through the step 1 rules.

![Step 3](figures/v3/combined.png)

| Candidates (8 samples) | random | static verdict | + generated inputs | oracle pass@8 |
|---|---|---|---|---|
| Base, unconstrained | 13.0 | 46.7 [33.9, 59.4] | 48.5 | 49.1 |
| Base, syntax | 26.1 | 60.6 [49.4, 71.4] | 67.4 | 74.6 |
| Base, + types | 36.4 | **63.0** [51.7, 73.8] | **74.2** [62.7, 84.9] | 80.0 |
| Run 1, unconstrained | 65.9 | 73.4 [62.1, 84.1] | 73.9 | 78.2 |
| Base, + types + backtracking | 42.5 | 61.7 [50.9, 72.5] | 71.4 [60.0, 82.1] | 76.4 |
| Run 1, + types | 62.7 | 71.1 [59.5, 81.8] | 72.3 | 76.4 |
| Run 1, + types + backtracking | 66.6 | **76.6** [65.8, 86.8] | 76.1 [65.0, 87.1] | 81.8 |
| Python base | 68.6 | 70.5 | 87.5 [79.3, 94.6] | 96.4 |

- **The constraint turns the base model's failures into candidates.** Base + types + static verdict beats base +
  static verdict without constraint by +21.2 [+7.6, +35.3] (against the saved samples of step 1).
- **No RL needed to reach run 1.** Base + types + static verdict vs run 1 unconstrained random sample: −3.3
  [−16.0, +9.3]; with generated inputs, vs run 1 + the same rule: −1.2 [−14.5, +11.8]. The base model's samples
  stay diverse under the constraint (pass@8 80.0, run 1 78.2).
- **Backtracking does not help selection for the base model** (static verdict 61.7 vs 63.0, −1.4 [−11.2, +8.5]):
  the programs it rescues are the ones selection already discarded. For run 1 it gives the best result without
  execution, 76.6, level with run 1 + static verdict on unconstrained samples (+2.3 [−4.8, +10.1]).
- **Python stays ahead when execution is allowed**: base + types + generated inputs vs Python + run-time spec +
  vote, −13.2 [−26.3, −0.4]; run 1 + types + backtracking, −11.3 [−21.9, −1.5]. With static information only,
  base + types −7.4 [−18.0, +3.2] and run 1 + types + backtracking +6.1 [−2.7, +14.8].

## 5. The key questions

- **Does constraining the base model close the gap with Python base without any RL?** About half of it. Greedy:
  32.7 → 52.7 against 70.9; sampled: 13.0 → 42.5 against 68.6 (with backtracking). Combined with static selection
  over 8 samples, the base model reaches 62–63 without execution, inside the noise of Python base's single sample
  (68.6) and of run 1 (66.4), but not with the same selection budget given to Python (87.5 with execution).
- **Does it add anything on top of run 1?** A little, and only with backtracking: +3.6 [0.0, +9.1] greedy,
  +0.7 [−4.3, +6.4] sampled, 99.5% of the programs compile. Without backtracking it costs 3.2 points. Run 1 +
  constraint + backtracking + static selection is the best result without execution (76.6), level with
  run 1 + static selection alone (+2.3 [−4.8, +10.1]).
- **What the compiler is good for at generation time**: filtering. Its refutations and compile errors are never
  wrong about a correct program, which makes static selection a free 8–13 points for every trained model, and
  turns a constrained base model into a usable sampler.

## 6. Honest notes

- **Selection is offline.** Step 1 re-uses the v1 samples; step 3 uses new constrained samples generated once
  (seed 0). One sample set per configuration; intervals are over tasks only.
- **Ties are expectations.** A real system breaks ties with log-probabilities or at random; reporting the
  expectation is the average of the random choice, not a best case.
- **Generated inputs are mine, not the benchmark's.** A simple type-based generator (small and medium ints, short
  lists, sometimes sorted), filtered by `requires` and disjoint from the test inputs. A better generator would help
  both languages.
- **The Python static rule runs the module.** "Defines the function" means `exec` of the module succeeds; there
  is no static analysis of Python here, by design (that is the point of comparison).
- **The visible examples are part of the graded tests.** The examples arm is reported apart for that reason.
- **The prefill changes the format.** Constrained runs start the answer with ```` ```veri ```` and stop at the
  closing fence; level none uses the same, and its greedy results equal the saved unprefilled ones.
- **Backtracking uses fixed, untuned thresholds** (2.5 units of rejected probability over 16 tokens, 3 refused
  endings, 8 backtracks per program), chosen on a smoke test of the first 8 test tasks before the measurement;
  no other setting was tried. Alternatives after going back are drawn from the model's exact distribution minus
  the banned token.
- **One sound edge.** A user function may in principle take a builtin's name (`def len(...)`); the scope level
  checks builtin argument counts only for names not defined so far. No program in the corpus does this.
- **The GPU is shared** with an Ollama service; no Ollama model was loaded during these runs and the VRAM watchdog
  of `run_v3.sh` / `run_v3_bt.sh` never fired (peak 12.0 GB of 16).

## 7. Reproduce

```bash
cd ~/llm-lang-v0 && . .venv/bin/activate
python -m pytest -q test_veri.py test_summary.py test_prefix.py   # test_prefix: reference solutions only
python test_prefix.py --workers 24          # full soundness test -> results/v3_prefix_test.json (~2 min)
python select_eval.py                        # step 1 -> results/v3_select.json (~1 min on 24 cores)
bash run_v3.sh                               # step 2: constrained decoding (base, run 1; 4 levels) + static analysis
                                             # ~22 min decoding + ~3 min analysis on an RTX 5080; logs/run_v3.log
bash run_v3_bt.sh                            # section 3b: the same with --backtrack 8 (~25 min + ~3 min analysis)
python cd_report.py                          # -> results/v3_cd.json (with and without backtracking)
python select_eval.py --name v3_cd_select --models \
  'Base, none=v3cd_base_none_veri_test=results/static/v3_cd.jsonl' \
  'Base, syntax=v3cd_base_syntax_veri_test=results/static/v3_cd.jsonl' \
  'Base, scope=v3cd_base_scope_veri_test=results/static/v3_cd.jsonl' \
  'Base, types=v3cd_base_types_veri_test=results/static/v3_cd.jsonl' \
  'Run 1, none=v3cd_rl1_none_veri_test=results/static/v3_cd.jsonl' \
  'Run 1, syntax=v3cd_rl1_syntax_veri_test=results/static/v3_cd.jsonl' \
  'Run 1, scope=v3cd_rl1_scope_veri_test=results/static/v3_cd.jsonl' \
  'Run 1, types=v3cd_rl1_types_veri_test=results/static/v3_cd.jsonl' \
  'Base, types+bt=v3cd_base_typesbt8_veri_test=results/static/v3_cd_bt.jsonl' ...   # and the other +bt levels
                                             # step 3 -> results/v3_cd_select.json (16 configurations)
python plots_v3.py                           # figures/v3/*.png
```
