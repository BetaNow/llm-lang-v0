"""Mutants of the reference solutions, used to score the contracts the model writes.

A mutant is the Veri reference solution with ONE small source change (comparison operator, arithmetic
operator, boolean operator, integer literal +/- 1). We keep the mutants that are really wrong and that
**survive the specification's contracts**: on at least one test they return a wrong answer silently.
These are the bugs a better contract could catch.

python mutants.py  -> data/mutants.json  {task_name: [{"src": ..., "revealing": [test indexes]}]}
                   -> data/wrong_outputs.json  {task_name: [{"test": i, "value": v, "from": "mutant"|"perturb"}]}

wrong_outputs.json is the bank used by reward v3: concrete (test input, wrong output) pairs that the
specification's contracts ACCEPT, so only a better contract written by the model can reject them. They come
from the mutants above (all their mutants, not only the 6 kept) and from small perturbations of the expected
outputs, which exist for nearly every task (unlike surviving mutants).
"""
from __future__ import annotations

import json
import random
import re

import harness
import veri

# (pattern, replacements). Patterns are applied to body lines only (not the signature or contracts).
MUTATIONS = [
    (r"<=", ["<"]), (r"(?<![<>=!-])<(?![=])", ["<="]), (r">=", [">"]), (r"(?<![<>=!-])>(?![=])", [">="]),
    (r"==", ["!="]), (r"!=", ["=="]),
    (r"(?<=\s)\+(?=\s)", ["-"]), (r"(?<=\s)-(?=\s)", ["+"]), (r"(?<=\s)\*(?=\s)", ["+"]),
    (r"//", ["%"]), (r"(?<=\s)%(?=\s)", ["//"]),
    (r"\band\b", ["or"]), (r"\bor\b", ["and"]),
    (r"(?<![\w])\d+(?![\w])", ["+1", "-1"]),
]
MAX_PER_TASK = 6


def body_mutants(ref_src: str):
    lines = ref_src.split("\n")
    first_body = next(i for i, l in enumerate(lines) if i > 0 and not l.strip().startswith(("requires", "ensures")))
    for li in range(first_body, len(lines)):
        line = lines[li]
        for pat, reps in MUTATIONS:
            for m in re.finditer(pat, line):
                for rep in reps:
                    if rep in ("+1", "-1"):
                        v = int(m.group()) + (1 if rep == "+1" else -1)
                        if v < 0:
                            continue
                        new = str(v)
                    else:
                        new = rep
                    mutated = line[:m.start()] + new + line[m.end():]
                    yield "\n".join(lines[:li] + [mutated] + lines[li + 1:])


def surviving_mutants(task, max_n=MAX_PER_TASK, seed=0):
    out, seen = [], set()
    for src in body_mutants(task["ref_veri"]):
        if src in seen:
            continue
        seen.add(src)
        r = veri.analyze(src)
        if not r["ok"]:
            continue
        prog = r["program"]  # the reference source already contains the specification contracts
        revealing = []
        for i, t in enumerate(task["tests"]):
            try:
                out_v = veri.call(prog, task["name"], veri.copyv(t["args"]), fuel=50_000)
            except (veri.VeriError, RecursionError):
                continue  # caught by the spec or crashes: not a silent bug on this test
            if not harness.same_value(out_v, t["expected"]):
                revealing.append(i)
        if revealing:
            out.append({"src": src, "revealing": revealing})
    random.Random(seed).shuffle(out)
    return out[:max_n]


MAX_PAIRS_EACH = 16  # per task: at most 16 pairs from mutants and 16 from perturbations


def perturbations(v):
    if isinstance(v, bool):
        return [not v]
    if isinstance(v, int):
        return [v + 1, v - 1, 0, -v, 2 * v, v + 2]
    out = []
    if v:
        out += [[], v[:-1], v[1:], v + [0], list(reversed(v)), sorted(v), [v[0] + 1] + v[1:], v[:-1] + [v[-1] - 1],
                v[1:] + v[:1], [x + 1 for x in v], [v[0]] * len(v)]
    else:
        out += [[0], [1]]
    return out


def wrong_output_bank(task, seed=0):
    spec_stub = harness.make_stub(task, task["contracts"])
    rng = random.Random(seed)

    def silent(i, val):
        t = task["tests"][i]
        return (not harness.same_value(val, t["expected"])) and harness.stub_accepts(spec_stub, task, t["args"], val)

    mut, seen = [], set()
    for src in body_mutants(task["ref_veri"]):
        r = veri.analyze(src)
        if not r["ok"]:
            continue
        for i, t in enumerate(task["tests"]):
            try:
                val = veri.call(r["program"], task["name"], veri.copyv(t["args"]), fuel=50_000)
            except (veri.VeriError, RecursionError):
                continue
            key = (i, veri.show(val))
            if key not in seen and silent(i, val):
                seen.add(key)
                mut.append({"test": i, "value": val, "from": "mutant"})
    per = []
    for i, t in enumerate(task["tests"]):
        for val in perturbations(t["expected"]):
            if isinstance(val, int) and not isinstance(val, bool) and abs(val) > 10**9:
                continue
            key = (i, veri.show(val))
            if key not in seen and silent(i, val):
                seen.add(key)
                per.append({"test": i, "value": val, "from": "perturb"})
    rng.shuffle(mut)
    rng.shuffle(per)
    return mut[:MAX_PAIRS_EACH] + per[:MAX_PAIRS_EACH]


if __name__ == "__main__":
    d = harness.load_tasks()
    res, stats = {}, []
    for split in ("train", "test"):
        for t in d[split]:
            res[t["name"]] = surviving_mutants(t)
            stats.append((split, t["name"], len(res[t["name"]])))
    with open("data/mutants.json", "w") as fh:
        json.dump(res, fh, indent=1)
    bank = {t["name"]: wrong_output_bank(t) for split in ("train", "test") for t in d[split]}
    with open("data/wrong_outputs.json", "w") as fh:
        json.dump(bank, fh)
    for split in ("train", "test"):
        ns = [len(bank[t["name"]]) for t in d[split]]
        nm = [sum(w["from"] == "mutant" for w in bank[t["name"]]) for t in d[split]]
        print(f"{split}: wrong-output bank: {sum(1 for n in ns if n)}/{len(ns)} tasks have pairs, "
              f"{sum(ns)} pairs ({sum(nm)} from mutants); empty: {[t['name'] for t in d[split] if not bank[t['name']]]}")
    for split in ("train", "test"):
        s = [n for sp, _, n in stats if sp == split]
        print(f"{split}: {sum(1 for n in s if n)}/{len(s)} tasks have mutants that survive the spec, "
              f"{sum(s)} mutants kept")
    print("no survivors:", [name for _, name, n in stats if n == 0])
