"""v3 step 2 report: compiler-constrained decoding against unconstrained decoding.

    python cd_report.py      -> results/v3_cd.json + printed tables

Inputs: results/v3cd_<model>_<level>_veri_test(.json|_samples.jsonl) from constrained.py, and as references
the saved evaluate.py samples (v1_base_veri_test, v1_rl_veri_test, v1_base_py_test). pass@1 intervals are 95%
bootstrap intervals over the 55 test tasks; differences are paired (same task resamples).
"""
from __future__ import annotations

import json
import os
import random
from collections import Counter, defaultdict

import harness

B = 10_000
MODELS = [("base", "Base"), ("rl1", "Run 1")]
LEVELS = ["none", "syntax", "scope", "types"]
BT = "bt8"  # constrained.py --backtrack 8: same levels with backtracking (level none = the hand-written loop)
REF = {"base": "v1_base_veri_test", "rl1": "v1_rl_veri_test"}
PY = "v1_base_py_test"
KINDS = ["parse_error", "name_error", "type_error", "missing_return", "signature_mismatch"]


def load(path):
    return [json.loads(l) for l in open(path)]


def per_task(rows, mode):
    d = defaultdict(list)
    for r in rows:
        if r["mode"] == mode:
            d[r["task"]].append(float(r["grade"]["passed"]))
    return {t: sum(v) / len(v) for t, v in d.items()}


def boot(vals, tasks, rng):
    pt = sum(vals[t] for t in tasks) / len(tasks)
    sims = sorted(sum(vals[t] for t in s) / len(s) for s in ([rng.choice(tasks) for _ in tasks] for _ in range(B)))
    return {"mean": round(pt, 4), "lo": round(sims[int(0.025 * B)], 4), "hi": round(sims[int(0.975 * B)], 4)}


def diff(a, b, tasks, rng):
    return boot({t: b[t] - a[t] for t in tasks}, tasks, rng)


def error_profile(rows):
    """Share of programs by first error (programs that compile count as 'compiles')."""
    c = Counter()
    for r in rows:
        g = r["grade"]
        if g["check"]:
            c["compiles"] += 1
        elif g["errors"]:
            k = g["errors"][0]["kind"]
            c[k if k in KINDS else "other"] += 1
        else:
            c["other"] += 1
    return {k: round(v / len(rows), 4) for k, v in c.items()}


def main():
    tasks = [t["name"] for t in harness.load_tasks()["test"]]
    out = {"models": {}, "python_base": {}}
    py = load(f"results/{PY}_samples.jsonl")
    pyv = {m: per_task(py, m) for m in ("greedy", "sampled")}
    for m in ("greedy", "sampled"):
        out["python_base"][m] = boot(pyv[m], tasks, random.Random(0))
    for key, label in MODELS:
        res = {}
        ref = load(f"results/{REF[key]}_samples.jsonl")
        refv = {m: per_task(ref, m) for m in ("greedy", "sampled")}
        levels = LEVELS + [lv + BT for lv in LEVELS if os.path.exists(f"results/v3cd_{key}_{lv}{BT}_veri_test.json")]
        rows = {lv: load(f"results/v3cd_{key}_{lv}_veri_test_samples.jsonl") for lv in levels}
        summ = {lv: json.load(open(f"results/v3cd_{key}_{lv}_veri_test.json")) for lv in levels}
        vals = {lv: {m: per_task(rows[lv], m) for m in ("greedy", "sampled")} for lv in levels}
        if "none" + BT in rows:  # the hand-written loop against HF generate, unconstrained greedy
            g0 = {r["task"]: r["text"] for r in rows["none"] if r["mode"] == "greedy"}
            g1 = {r["task"]: r["text"] for r in rows["none" + BT] if r["mode"] == "greedy"}
            res["loop_check_identical_greedy"] = f"{sum(g0[t] == g1[t] for t in g0)}/{len(g0)}"
        res["saved_evaluate_py"] = {m: boot(refv[m], tasks, random.Random(0)) for m in ("greedy", "sampled")}
        for lv in levels:
            r = {}
            for m in ("greedy", "sampled"):
                rng = random.Random(0)
                rs = [x for x in rows[lv] if x["mode"] == m]
                s = summ[lv][m]
                r[m] = {
                    "pass@1": boot(vals[lv][m], tasks, rng),
                    "vs_none": diff(vals["none"][m], vals[lv][m], tasks, rng),
                    "vs_no_backtrack": diff(vals[lv[:-len(BT)]][m], vals[lv][m], tasks, rng) if lv.endswith(BT) else None,
                    "vs_python_base": diff(pyv[m], vals[lv][m], tasks, rng),
                    "errors": error_profile(rs),
                    "ended": {k: round(v / len(rs), 4) for k, v in Counter(x["cd"]["ended"] for x in rs).items()},
                    "programs_with_intervention": round(s["programs_with_any_intervention"], 4),
                    "off_top_steps_per_program": round(s["off_top_steps_per_program"], 3),
                    "share_tokens_off_top": round(s["share_tokens_off_top"], 4),
                    "tokens_mean": round(s["tokens_mean"], 1),
                    "wall_s_per_program": round(s["wall_s_per_program"], 3),
                    "check_s_per_program": round(s["check_s_per_program"], 3),
                }
                r[m]["wall_overhead_vs_none"] = round(s["wall_s_per_program"] / summ["none"][m]["wall_s_per_program"], 2)
                for k in ("backtracks_per_program", "programs_with_backtrack", "discarded_tokens_per_program"):
                    if k in s:
                        r[m][k] = round(s[k], 3)
            res[lv] = r
        out["models"][label] = res
    with open("results/v3_cd.json", "w") as fh:
        json.dump(out, fh, indent=1)
    pct = lambda b: f"{100 * b['mean']:5.1f} [{100 * b['lo']:5.1f}, {100 * b['hi']:5.1f}]"
    sg = lambda b: f"{100 * b['mean']:+5.1f} [{100 * b['lo']:+5.1f}, {100 * b['hi']:+5.1f}]"
    print("Python base:", "greedy", pct(out["python_base"]["greedy"]), " sampled", pct(out["python_base"]["sampled"]))
    for label, res in out["models"].items():
        print(f"== {label}  (saved evaluate.py: greedy {pct(res['saved_evaluate_py']['greedy'])}, "
              f"sampled {pct(res['saved_evaluate_py']['sampled'])})")
        if "loop_check_identical_greedy" in res:
            print("  hand-written loop vs generate, identical greedy programs:", res["loop_check_identical_greedy"])
        for lv in [k for k in res if k in LEVELS or k.endswith(BT)]:
            for m in ("greedy", "sampled"):
                r = res[lv][m]
                extra = f"  vs no backtrack {sg(r['vs_no_backtrack'])}" if r.get("vs_no_backtrack") else ""
                print(f"  {lv:10s} {m:7s} pass@1 {pct(r['pass@1'])}  vs none {sg(r['vs_none'])}  vs Python {sg(r['vs_python_base'])}{extra}")
                if "backtracks_per_program" in r:
                    print(f"          backtracks/program {r['backtracks_per_program']}, programs with one "
                          f"{100 * r['programs_with_backtrack']:.0f}%, discarded tokens/program {r['discarded_tokens_per_program']}")
                print(f"          errors {r['errors']}  ended {r['ended']}")
                print(f"          intervened {100 * r['programs_with_intervention']:.0f}% of programs, "
                      f"{r['off_top_steps_per_program']} off-top steps/program ({100 * r['share_tokens_off_top']:.1f}% of tokens), "
                      f"{r['tokens_mean']} tokens, {r['wall_s_per_program']} s/program (x{r['wall_overhead_vs_none']}), "
                      f"checker {r['check_s_per_program']} s/program")


if __name__ == "__main__":
    main()
