# Veri

**Can a small language model learn a programming language built so that its code can be checked by a machine?**

Veri is a small Python-like language with strict types and contracts. This repository contains the language, a static
analyser, a benchmark of 164 tasks, and the experiments that taught Veri to Qwen2.5-Coder-1.5B with reinforcement
learning (GRPO) on a single RTX 5080.

> **Status: stopped (January 2027).** On 17 December 2026, Anthropic released
> [Rattle](https://github.com/anthropics/rattle), a language where AI-written code comes with contracts and
> machine-checked proofs, down to the compiled program. It covers the idea behind Veri and goes much further, so I
> stopped here. I may come back to it later with a different angle. The code, data and results stay available as they
> are.

## The language

```
def count_big(xs: list[int], limit: int) -> int:
    ensures 0 <= result <= len(xs)
    let n: int = 0
    for x in xs:
        if x > limit:
            n += 1
    return n
```

`python veri.py summarize count_big.veri` describes the function without running it:

```
count_big(xs: list[int], limit: int) -> int
  result: int in [0, +inf)
  always: result <= len(xs)
  run-time errors: none possible
  ensures: PROVED
```

## What I found

Share of correct programs on 55 test tasks that were never used in training:

| Model and method | Correct |
|---|---|
| Base model, Veri | 10.4% |
| After reinforcement learning, Veri | 66.4% |
| Same, with the compiler guiding generation and choosing among 8 programs | **76.6%** |
| Base model, Python | 68.6% |
| Base model, Python, choosing among 8 programs by running them | **87.5%** |

With 55 tasks, these figures are precise to about ±12 points.

- **The model can learn a new language from rewards alone.** No Veri program was used as training data; the prompt
  only contains a one-page guide to the language.
- **The compiler is useful while the model writes.** It can block invalid code as it is generated and discard wrong
  programs without running them.
- **Python is still ahead** as soon as programs can be run. Veri did not beat it.
- **Contracts are the weak point.** Under reinforcement learning, the model mostly stops writing them, or writes
  useless ones. A vague contract also lets wrong programs through: the analyser "proves" 18–44% of them.

## Reports

Each step has its own report, with the method, the confidence intervals and what went wrong.

| Report | Question |
|---|---|
| [v0](REPORT_V0.md) | Can the model learn Veri? |
| [v1](REPORT_V1.md) | Larger benchmark: can the model learn to write good contracts? |
| [v2](REPORT_V2.md) | Can the compiler describe the code, and does the model use that? |
| [v3](REPORT_V3.md) | What if the compiler helps during generation? |

The trained adapters are in the [releases](https://github.com/BetaNow/llm-lang-v0/releases).

## Try it

**In a browser:** open [`demo/index.html`](demo/index.html) after cloning. The page looks for a wrong program that your
contract still accepts ([details](demo/README.md)).

**On the command line**, without a GPU:

```bash
pip install z3-solver pytest
python -m pytest -q test_veri.py test_summary.py   # tests of the language and the analyser
python veri.py summarize count_big.veri            # save the example above in this file first
```

**Training and evaluation** need an NVIDIA GPU with 16 GB. `setup.sh` installs the environment, and the last section
of each report lists the commands.

## Where things are

| Files | Content |
|---|---|
| `veri.py`, `veri_summary.py`, `veri_prefix.py` | The language, the static analyser, the checker for unfinished programs |
| `tasks*.py`, `data/` | The benchmark |
| `harness.py`, `evaluate.py`, `train_grpo.py`, `sft_warmup.py` | Prompts and grading, evaluation, training |
| `constrained.py`, `backtrack.py`, `select_eval.py` | Compiler-guided generation and selection |
| `results/`, `logs/`, `figures/` | Every generated program, run logs, plots |
| `demo/` | The browser demo |
