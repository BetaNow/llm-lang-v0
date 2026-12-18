"""Phase C of v2: run 5 (reward v5 = v1 + 0.1 when the static analyser PROVES the spec) against run 1.

    python phase_c_report.py   -> results/v2_phase_c.json + printed table

Static verdicts come from static_eval.py: run 1 from results/static/v2_test.jsonl (tag v1_rl_veri_test),
run 5 from results/static/v2_rl5_test.jsonl (tag v2_rl5_veri_test). Shares are ratios over programs; the 95%
intervals and the paired differences (run 5 - run 1) come from one bootstrap over tasks: each resample draws
tasks with replacement and both models are evaluated on the same draw.
"""
from __future__ import annotations

import json
import random
from collections import defaultdict

from static_report import spec_strength

B = 10_000
RUNS = [("v1_rl_veri_test", "results/static/v2_test.jsonl", "Run 1"),
        ("v2_rl5_veri_test", "results/static/v2_rl5_test.jsonl", "Run 5")]


def load(tag, path):
    rows = [json.loads(l) for l in open(path)]
    return [r for r in rows if r.get("tag") == tag]


def counts(rows, num, den):
    by = defaultdict(lambda: [0, 0])
    for r in rows:
        if den(r):
            by[r["task"]][1] += 1
            by[r["task"]][0] += bool(num(r))
    return by


def compare(a_rows, b_rows, num, den, rng):
    a, b = counts(a_rows, num, den), counts(b_rows, num, den)
    tasks = sorted(set(a) | set(b))

    def share(by, ts):
        n = sum(by[t][1] for t in ts if t in by)
        return sum(by[t][0] for t in ts if t in by) / n if n else None

    pa, pb = share(a, tasks), share(b, tasks)
    sa, sb, sd = [], [], []
    for _ in range(B):
        ts = [rng.choice(tasks) for _ in tasks]
        x, y = share(a, ts), share(b, ts)
        if x is not None:
            sa.append(x)
        if y is not None:
            sb.append(y)
        if x is not None and y is not None:
            sd.append(y - x)

    def ci(v):
        v = sorted(v)
        return [round(v[int(0.025 * len(v))], 4), round(v[int(0.975 * len(v))], 4)] if v else None

    na = sum(x[1] for x in a.values())
    nb = sum(x[1] for x in b.values())
    return {"run1": {"share": None if pa is None else round(pa, 4), "ci": ci(sa), "k": sum(x[0] for x in a.values()), "n": na},
            "run5": {"share": None if pb is None else round(pb, 4), "ci": ci(sb), "k": sum(x[0] for x in b.values()), "n": nb},
            "diff": {"mean": None if pa is None or pb is None else round(pb - pa, 4), "ci": ci(sd)}}


def main():
    strength = spec_strength()
    rng = random.Random(0)
    data = {}
    for tag, path, label in RUNS:
        rows = load(tag, path)
        for r in rows:
            r["strength"] = strength[r["task"]]
        data[label] = rows
    proved = lambda r: r.get("status") == "ok" and r["spec"]["verdict"] == "PROVED"
    ok = lambda r: r.get("status") == "ok"
    out = {}
    for sub in ("all", "strong", "weak"):
        f = lambda r: sub == "all" or r["strength"] == sub
        a = [r for r in data["Run 1"] if f(r)]
        b = [r for r in data["Run 5"] if f(r)]
        out[sub] = {
            "pass_all_programs": compare(a, b, lambda r: r["passed"], lambda r: True, rng),
            "proved_and_correct_all_programs": compare(a, b, lambda r: r["passed"] and proved(r), lambda r: True, rng),
            "proved_among_correct": compare(a, b, proved, lambda r: ok(r) and r["passed"], rng),
            "proved_among_wrong": compare(a, b, proved, lambda r: ok(r) and not r["passed"], rng),
            "proved_among_compiled": compare(a, b, proved, ok, rng),
            "caught_statically_among_wrong": compare(
                a, b, lambda r: r["spec"]["verdict"] == "REFUTED" or any(e.get("confirmed") for e in r["summary"]["errors"]),
                lambda r: ok(r) and not r["passed"], rng),
        }
    with open("results/v2_phase_c.json", "w") as fh:
        json.dump(out, fh, indent=1)
    pct = lambda x: "  –  " if x is None else f"{100 * x:5.1f}"
    for sub, d in out.items():
        print(f"== {sub}")
        for k, v in d.items():
            r1, r5, df = v["run1"], v["run5"], v["diff"]
            c = lambda z: "" if not z else f"[{100 * z[0]:.1f}, {100 * z[1]:.1f}]"
            print(f"  {k:32s} run1 {pct(r1['share'])} {c(r1['ci'])} ({r1['k']}/{r1['n']})   run5 {pct(r5['share'])} "
                  f"{c(r5['ci'])} ({r5['k']}/{r5['n']})   diff {pct(df['mean'])} {c(df['ci'])}")


if __name__ == "__main__":
    main()
