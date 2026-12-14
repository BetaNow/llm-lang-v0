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


def genuine_bug_detection(records, tasks):
    """Separate real bugs from false alarms in Veri.

    Every failing test run (on programs that passed the checker) is re-run with ALL contracts removed:
      * raw result correct  -> false alarm: a contract written by the model was too strict
        (the specification's own contracts hold on every expected output, so it cannot be one of them);
      * raw result wrong or crashing -> genuine bug; it was *flagged* if, with contracts, it produced a
        structured error rather than a silent wrong answer.
    """
    by = {t["name"]: t for t in tasks}
    c = Counter()
    for r in records:
        g = r["grade"]
        if not g["check"] or all(o == "ok" for o in g["outcomes"]):
            continue
        t = by[r["task"]]
        prog = veri.parse(harness.extract_code(r["text"], t["name"]))
        for f in prog.funcs.values():
            f.contracts = []
        for test, o in zip(t["tests"], g["outcomes"]):
            if o == "ok":
                continue
            try:
                out = veri.call(prog, t["name"], veri.copyv(test["args"]), fuel=100_000)
                raw_ok = harness.same_value(out, test["expected"])
            except (veri.VeriError, RecursionError):
                raw_ok = False
            if raw_ok:
                c["false_alarm_model_contract_too_strict"] += 1
            elif o == "wrong_answer":
                c["genuine_bug_silent"] += 1
            else:
                c["genuine_bug_flagged:" + o] += 1
    genuine = sum(v for k, v in c.items() if k.startswith("genuine"))
    flagged = sum(v for k, v in c.items() if k.startswith("genuine_bug_flagged"))
    return {"genuine_bug_runs": genuine, "flagged": flagged,
            "flagged_share": round(flagged / genuine, 3) if genuine else None,
            "false_alarms": c.get("false_alarm_model_contract_too_strict", 0), "detail": dict(c.most_common())}


def contract_quality(records, tasks):
    """Contracts the model wrote itself, scored by mutation testing (harness.grade_contracts), per mode."""
    by = {t["name"]: t for t in tasks}
    out = {}
    for mode in ("greedy", "sampled"):
        cs = [harness.grade_contracts(r["text"], by[r["task"]]) for r in records if r["mode"] == mode]
        cs = [c for c in cs if c["valid"]]
        own = [c for c in cs if c["n_own"]]
        withm = [c for c in cs if c["n_mutants"]]
        out[mode] = {
            "programs": len(cs),
            "own_contracts_per_program": round(sum(c["n_own"] for c in cs) / max(1, len(cs)), 3),
            "share_with_own_contracts": round(len(own) / max(1, len(cs)), 3),
            "sound_share_of_those": round(sum(bool(c["sound"]) for c in own) / max(1, len(own)), 3),
            "mutant_kill_rate": round(sum(c["kills"] for c in withm) / max(1, sum(c["n_mutants"] for c in withm)), 3),
            "share_with_result_clause": round(sum(c["n_result"] > 0 for c in cs) / max(1, len(cs)), 3),
            "wrong_output_rejection": round(sum(c["score_v3"] for c in cs) / max(1, len(cs)), 3),
        }
    return out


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
            entry["genuine_bug_detection"] = genuine_bug_detection(recs, d[split])
            entry["contract_quality"] = contract_quality(recs, d[split])
            entry["static_rejections_first_error"] = dict(static_rejections(recs))
            neg = sum(1 for r in recs for e in r["grade"]["errors"] if "negative" in e.get("message", ""))
            entry["negative_index_errors"] = neg
        out[tag] = entry
    with open("results/bug_analysis.json", "w") as fh:
        json.dump(out, fh, indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main(sys.argv[1:])
