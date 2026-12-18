"""Soundness test of the prefix checker (veri_prefix.py): zero false rejections is a hard requirement.

    python test_prefix.py [--workers 24] [--limit N]    # -> results/v3_prefix_test.json, exit 1 on any failure
    python -m pytest -q test_prefix.py                  # quick version (reference solutions only)

Corpus: the reference solution of every task (train and test), and every distinct saved Veri sample that
compiles (grade check = True) in results/*veri_*_samples.jsonl. For each program and each level, EVERY
character prefix must be viable and the whole program must pass complete_ok. As a measure of power, the same
is run on the distinct saved samples that do not compile: how many are rejected, and how early.
"""
from __future__ import annotations

import argparse
import glob
import json
import sys
from concurrent.futures import ProcessPoolExecutor

import harness
import veri_prefix as vp


def corpus():
    tasks = {t["name"]: t for s in ("train", "test") for t in harness.load_tasks()[s]}
    good, bad, seen = [], [], set()
    for name, t in tasks.items():
        seen.add((name, t["ref_veri"]))
        good.append({"src": "ref", "task": name, "code": t["ref_veri"]})
    for path in sorted(glob.glob("results/*veri_*_samples.jsonl")):
        for line in open(path):
            r = json.loads(line)
            code = harness.extract_code(r["text"], r["task"])
            if code is None or r["task"] not in tasks or (r["task"], code) in seen:
                continue
            seen.add((r["task"], code))
            (good if r["grade"]["check"] else bad).append({"src": path, "task": r["task"], "code": code})
    return tasks, good, bad


def check_good(item):
    """All prefixes viable and the whole program accepted, at every level. Returns failures."""
    task = TASKS[item["task"]]
    code = item["code"]
    fails = []
    for level in vp.LEVELS:
        for k in range(len(code) + 1):
            if not vp.viable(code[:k], level):
                fails.append({"level": level, "task": item["task"], "src": item["src"], "at": k,
                              "prefix_tail": code[max(0, k - 60):k], "code": code})
                break
        if not vp.complete_ok(code, level, task):
            fails.append({"level": level, "task": item["task"], "src": item["src"], "at": "complete", "code": code})
    return fails


def check_bad(item):
    """First rejected prefix per level (None = never rejected, 'complete' = only the end check rejects)."""
    task = TASKS[item["task"]]
    code = item["code"]
    out = {}
    for level in vp.LEVELS:
        out[level] = None
        for k in range(len(code) + 1):
            if not vp.viable(code[:k], level):
                out[level] = k / max(1, len(code))
                break
        if out[level] is None and not vp.complete_ok(code, level, task):
            out[level] = "complete"
    return out


TASKS = {t["name"]: t for s in ("train", "test") for t in harness.load_tasks()[s]}


def test_reference_solutions():
    for t in TASKS.values():
        assert not check_good({"src": "ref", "task": t["name"], "code": t["ref_veri"]}), t["name"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()
    _, good, bad = corpus()
    if a.limit:
        good, bad = good[: a.limit], bad[: a.limit]
    print(f"compiling programs: {len(good)}  non-compiling: {len(bad)}", flush=True)
    with ProcessPoolExecutor(a.workers) as ex:
        fails = [f for fs in ex.map(check_good, good, chunksize=8) for f in fs]
        power = list(ex.map(check_bad, bad, chunksize=8))
    res = {"n_good": len(good), "n_refs": sum(g["src"] == "ref" for g in good), "n_bad": len(bad),
           "n_good_chars": sum(len(g["code"]) + 1 for g in good), "false_rejections": fails, "power": {}}
    for level in vp.LEVELS:
        v = [p[level] for p in power]
        early = [x for x in v if isinstance(x, float)]
        res["power"][level] = {"rejected": sum(x is not None for x in v), "rejected_before_end": len(early),
                               "median_position": sorted(early)[len(early) // 2] if early else None}
    with open("results/v3_prefix_test.json", "w") as fh:
        json.dump(res, fh, indent=1)
    print(json.dumps({k: v for k, v in res.items() if k != "false_rejections"}, indent=1))
    print("false rejections:", len(fails))
    for f in fails[:20]:
        print(json.dumps(f)[:600])
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
