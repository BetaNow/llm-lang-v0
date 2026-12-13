"""Failure analysis: which bugs are reported by a structured error, and which ones
go through silently (wrong answer, no error)?

For each failing test run:
  * Python: exception (reported) or silent wrong answer;
  * Veri:   structured error (contract, index, ...) or silent wrong answer.
Veri counterfactual: re-run the same programs WITHOUT their `ensures` to count the
faulty runs that, without contracts, would have become silent wrong answers.

python analysis.py base_veri_test rl_veri_test base_py_test  -> results/bug_analysis.json
"""
from __future__ import annotations

import json
import sys
from collections import Counter

import harness
import veri


def load(tag):
    with open(f"results/{tag}_samples.jsonl") as fh:
        return [json.loads(l) for l in fh]


def failing_runs(records):
    """Failing test runs, on programs that parsed (and passed the check, for Veri)."""
    c = Counter()
    for r in records:
        g = r["grade"]
        for o in g.get("outcomes", []):
            if o != "ok":
                c["silent_wrong_answer" if o == "wrong_answer" else "flagged:" + o] += 1
    return c


def counterfactual_no_ensures(records, tasks):
    """For each test where an `ensures` failed: what happens without the ensures?"""
    by = {t["name"]: t for t in tasks}
    c = Counter()
    for r in records:
        g = r["grade"]
        if not g["check"] or "ensures_violation" not in g["outcomes"]:
            continue
        t = by[r["task"]]
        prog = veri.parse(harness.extract_code(r["text"], t["name"]))
        for f in prog.funcs.values():
            f.contracts = [k for k in f.contracts if k.kind != "ensures"]
        for test, o in zip(t["tests"], g["outcomes"]):
            if o != "ensures_violation":
                continue
            try:
                out = veri.call(prog, t["name"], veri.copyv(test["args"]), fuel=100_000)
                c["would_be_silent_wrong_answer" if not harness.same_value(out, test["expected"]) else "contract_too_strict_answer_ok"] += 1
            except veri.VeriError as e:
                c["other_error:" + e.kind] += 1
    return c


def static_rejections(records):
    c = Counter()
    for r in records:
        g = r["grade"]
        if g["parse"] and not g["check"]:
            c[g["errors"][0]["kind"]] += 1
    return c


def summarize(c: Counter):
    total = sum(c.values())
    silent = c.get("silent_wrong_answer", 0)
    return {"failing_test_runs": total, "silent": silent, "flagged": total - silent,
            "silent_share": round(silent / total, 3) if total else None, "detail": dict(c.most_common())}


def main(tags):
    d = harness.load_tasks()
    out = {}
    for tag in tags:
        recs = load(tag)
        split = tag.rsplit("_", 1)[1]
        entry = {"n_programs": len(recs), "failing_runs": summarize(failing_runs(recs))}
        if "_veri_" in tag:
            entry["counterfactual_without_ensures"] = dict(counterfactual_no_ensures(recs, d[split]))
            entry["static_rejections_first_error"] = dict(static_rejections(recs))
            neg = sum(1 for r in recs for e in r["grade"]["errors"] if "negative" in e.get("message", ""))
            entry["negative_index_errors"] = neg
        out[tag] = entry
    with open("results/bug_analysis.json", "w") as fh:
        json.dump(out, fh, indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main(sys.argv[1:])
