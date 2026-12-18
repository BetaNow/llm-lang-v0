"""v3 step 2 report: compiler-constrained decoding against unconstrained decoding.

    python cd_report.py      -> results/v3_cd.json + printed tables

Inputs: results/v3cd_<model>_<level>_veri_test(.json|_samples.jsonl) from constrained.py, and as references
the saved evaluate.py samples (v1_base_veri_test, v1_rl_veri_test, v1_base_py_test). pass@1 intervals are 95%
bootstrap intervals over the 55 test tasks; differences are paired (same task resamples).
"""
from __future__ import annotations

import json
import random
from collections import Counter, defaultdict

import harness

B = 10_000
MODELS = [("base", "Base"), ("rl1", "Run 1")]
LEVELS = ["none", "syntax", "scope", "types"]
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
        rows = {lv: load(f"results/v3cd_{key}_{lv}_veri_test_samples.jsonl") for lv in LEVELS}
        summ = {lv: json.load(open(f"results/v3cd_{key}_{lv}_veri_test.json")) for lv in LEVELS}
        vals = {lv: {m: per_task(rows[lv], m) for m in ("greedy", "sampled")} for lv in LEVELS}
        res["saved_evaluate_py"] = {m: boot(refv[m], tasks, random.Random(0)) for m in ("greedy", "sampled")}
        for lv in LEVELS:
            r = {}
            for m in ("greedy", "sampled"):
                rng = random.Random(0)
                rs = [x for x in rows[lv] if x["mode"] == m]
                s = summ[lv][m]
                r[m] = {
                    "pass@1": boot(vals[lv][m], tasks, rng),
                    "vs_none": diff(vals["none"][m], vals[lv][m], tasks, rng),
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
        for lv in LEVELS:
            for m in ("greedy", "sampled"):
                r = res[lv][m]
                print(f"  {lv:7s} {m:7s} pass@1 {pct(r['pass@1'])}  vs none {sg(r['vs_none'])}  vs Python {sg(r['vs_python_base'])}")
                print(f"          errors {r['errors']}  ended {r['ended']}")
                print(f"          intervened {100 * r['programs_with_intervention']:.0f}% of programs, "
                      f"{r['off_top_steps_per_program']} off-top steps/program ({100 * r['share_tokens_off_top']:.1f}% of tokens), "
                      f"{r['tokens_mean']} tokens, {r['wall_s_per_program']} s/program (x{r['wall_overhead_vs_none']}), "
                      f"checker {r['check_s_per_program']} s/program")


if __name__ == "__main__":
    main()
