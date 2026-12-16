"""Tables for phase A of v2, from results/static/v2_test.jsonl (written by static_eval.py).

    python static_report.py results/static/v2_test.jsonl  -> results/v2_static_stats.json + printed tables

Units: one row = one generated program (greedy and sampled programs of the v1 test set). Shares are ratios
over programs; their 95% intervals come from a bootstrap over TASKS (tasks resampled with replacement,
programs kept together with their task), like stats.py.

Definitions, for programs that compile:
  wrong            fails at least one task test (graded as in v1: specification + the model's own contracts)
  flagged at run   at least one failing test fails loudly (ensures violation, run-time error) rather than silently
  caught statically  the spec check is REFUTED (a confirmed failing input) or a possible run-time error was
                   confirmed by running the program on the analyser's witness input
  warned           the summary reports at least one possible run-time error (confirmed or not)
"""
from __future__ import annotations

import json
import random
import sys
from collections import defaultdict

import harness

B = 10_000
TAGS = [("v1_base_veri_test", "Base"), ("v1_rl_veri_test", "Run 1"), ("v1_rl3_veri_test", "Run 3"),
        ("v1_rl4c_veri_test", "Run 4c")]


def spec_strength():
    bank = harness.load_wrong_outputs()
    return {t["name"]: ("weak" if bank.get(t["name"]) else "strong") for s in ("train", "test")
            for t in harness.load_tasks()[s]}


def ratio_boot(rows, num, den, rng):
    """Share of rows with num(r) among rows with den(r), bootstrap over tasks."""
    by = defaultdict(lambda: [0, 0])
    for r in rows:
        if den(r):
            by[r["task"]][1] += 1
            by[r["task"]][0] += bool(num(r))
    tasks = sorted(by)
    n = sum(by[t][1] for t in tasks)
    if not n:
        return {"share": None, "n": 0}
    k = sum(by[t][0] for t in tasks)
    sims = []
    for _ in range(B):
        s = [by[rng.choice(tasks)] for _ in tasks]
        d = sum(x[1] for x in s)
        sims.append(sum(x[0] for x in s) / d if d else 0.0)
    sims.sort()
    return {"share": round(k / n, 4), "lo": round(sims[int(0.025 * B)], 4), "hi": round(sims[int(0.975 * B)], 4),
            "k": k, "n": n}


def loud(r):
    return any(o not in ("ok", "wrong_answer") for o in r.get("outcomes", []))


def confirmed_error(r):
    return any(e.get("confirmed") for e in r["summary"]["errors"])


def warned(r):
    return bool(r["summary"]["errors"])


def caught(r):
    return r["spec"]["verdict"] == "REFUTED" or confirmed_error(r)


def main(path):
    rows = [json.loads(l) for l in open(path)]
    strength = spec_strength()
    rng = random.Random(0)
    out = {"tags": {}, "refs": {}}
    refs = [r for r in rows if r["tag"] == "ref" and r["split"] == "test"]
    out["refs"] = {
        "tasks": len(refs),
        "verdicts": {v: sum(r.get("spec", {}).get("verdict") == v for r in refs)
                     for v in ("PROVED", "UNKNOWN", "REFUTED", "NO_ENSURES")},
        "warned": sum(warned(r) for r in refs if r["status"] == "ok"),
    }
    print("reference solutions (test):", out["refs"])
    for tag, label in TAGS:
        rs = [r for r in rows if r["tag"] == tag]
        for r in rs:
            r["strength"] = strength[r["task"]]
        comp = [r for r in rs if not r["status"].startswith("invalid")]
        ok = [r for r in comp if r["status"] == "ok"]
        res = {"programs": len(rs), "compiled": len(comp), "analysed": len(ok),
               "not_analysed": {s: sum(r["status"] == s for r in comp) for s in ("unsupported", "budget", "crash")}}
        for sub in ("all", "strong", "weak"):
            sel = [r for r in ok if sub == "all" or r["strength"] == sub]
            wrong = lambda r: not r["passed"]
            right = lambda r: r["passed"]
            d = {
                "wrong_programs": sum(map(wrong, sel)),
                "correct_programs": sum(map(right, sel)),
                # among wrong programs
                "wrong_caught_statically": ratio_boot(sel, caught, wrong, rng),
                "wrong_refuted": ratio_boot(sel, lambda r: r["spec"]["verdict"] == "REFUTED", wrong, rng),
                "wrong_confirmed_error": ratio_boot(sel, confirmed_error, wrong, rng),
                "wrong_warned": ratio_boot(sel, lambda r: caught(r) or warned(r), wrong, rng),
                "wrong_flagged_at_run_time": ratio_boot(sel, loud, wrong, rng),
                "wrong_caught_statically_or_flagged": ratio_boot(sel, lambda r: caught(r) or loud(r), wrong, rng),
                "silent_wrong_caught_statically": ratio_boot(sel, caught, lambda r: wrong(r) and not loud(r), rng),
                "wrong_proved": ratio_boot(sel, lambda r: r["spec"]["verdict"] == "PROVED", wrong, rng),
                # among correct programs
                "correct_proved": ratio_boot(sel, lambda r: r["spec"]["verdict"] == "PROVED", right, rng),
                "correct_unknown": ratio_boot(sel, lambda r: r["spec"]["verdict"] == "UNKNOWN", right, rng),
                "correct_refuted": ratio_boot(sel, lambda r: r["spec"]["verdict"] == "REFUTED", right, rng),
                "correct_no_ensures": ratio_boot(sel, lambda r: r["spec"]["verdict"] == "NO_ENSURES", right, rng),
                "correct_warned": ratio_boot(sel, warned, right, rng),
                "correct_confirmed_error": ratio_boot(sel, confirmed_error, right, rng),
            }
            res[sub] = d
        out["tags"][tag] = res
        a = res["all"]
        f = lambda x: "  –  " if x["share"] is None else f"{100 * x['share']:5.1f} [{100 * x['lo']:4.1f}, {100 * x['hi']:4.1f}] ({x['k']}/{x['n']})"
        print(f"\n== {label} ({tag}): {res['programs']} programs, {res['compiled']} compile, {res['analysed']} analysed, "
              f"not analysed {res['not_analysed']}")
        for sub in ("all", "strong", "weak"):
            d = res[sub]
            print(f"  [{sub}] wrong {d['wrong_programs']}, correct {d['correct_programs']}")
            for k in ("wrong_caught_statically", "wrong_refuted", "wrong_confirmed_error", "wrong_flagged_at_run_time",
                      "wrong_caught_statically_or_flagged", "silent_wrong_caught_statically", "wrong_warned", "wrong_proved",
                      "correct_proved", "correct_unknown", "correct_refuted", "correct_warned", "correct_confirmed_error"):
                print(f"     {k:36s} {f(d[k])}")
    with open("results/v2_static_stats.json", "w") as fh:
        json.dump(out, fh, indent=1)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "results/static/v2_test.jsonl")
