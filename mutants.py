"""Mutants of the reference solutions, used to score the contracts the model writes.

A mutant is the Veri reference solution with ONE small source change (comparison operator, arithmetic
operator, boolean operator, integer literal +/- 1). We keep the mutants that are really wrong and that
**survive the specification's contracts**: on at least one test they return a wrong answer silently.
These are the bugs a better contract could catch.

python mutants.py  -> data/mutants.json  {task_name: [{"src": ..., "revealing": [test indexes]}]}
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


if __name__ == "__main__":
    d = harness.load_tasks()
    res, stats = {}, []
    for split in ("train", "test"):
        for t in d[split]:
            res[t["name"]] = surviving_mutants(t)
            stats.append((split, t["name"], len(res[t["name"]])))
    with open("data/mutants.json", "w") as fh:
        json.dump(res, fh, indent=1)
    for split in ("train", "test"):
        s = [n for sp, _, n in stats if sp == split]
        print(f"{split}: {sum(1 for n in s if n)}/{len(s)} tasks have mutants that survive the spec, "
              f"{sum(s)} mutants kept")
    print("no survivors:", [name for _, name, n in stats if n == 0])
