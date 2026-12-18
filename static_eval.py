"""Phase A of v2: run the static analyser (veri_summary.py) on reference solutions and on saved generations.

For every program:
  * the summary of the task function (requires of the specification assumed; the body only, no ensures);
  * the possible run-time errors, each confirmed or not by a concrete run on the witness input;
  * the spec check: PROVED / REFUTED (confirmed by a concrete run) / UNKNOWN against the task's ensures;
  * a soundness check on every task test: the concrete result (or error) of the body must lie inside the summary.

    python static_eval.py --refs                      # reference solutions of all 164 tasks
    python static_eval.py --tags v1_base_veri_test v1_rl_veri_test ...   # results/<tag>_samples.jsonl
Output: results/static/<name>.jsonl (one line per program), and a short report on stdout.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import harness
import veri
import veri_summary as vs

OUT_DIR = "results/static"


def build(text, task):
    """The program as the harness runs it. -> (full, spec_only, body, error)"""
    code = harness.extract_code(text, task["name"])
    if code is None:
        return None, None, None, "no code"
    try:
        prog = veri.parse(code)
    except (veri.VeriError, RecursionError):
        return None, None, None, "parse"
    spec = harness.task_func(task)
    f = prog.funcs.get(task["name"])
    if f is None or f.params != spec.params or f.ret != spec.ret:
        return None, None, None, "signature"
    have = {c.text for c in f.contracts}
    f.contracts = f.contracts + [c for c in spec.contracts if c.text not in have]
    if veri.check(prog):
        return None, None, None, "check"
    import copy
    spec_only = copy.deepcopy(prog)
    spec_only.funcs[task["name"]].contracts = list(spec.contracts)
    body = vs.body_only(prog, task["name"])
    return prog, spec_only, body, None


def analyse(job):
    """job = (key, text, task). Never raises (a Z3 segfault is caught by the parent: see run_isolated)."""
    key, text, task = job
    t0 = time.time()
    rec = {"key": key, "task": task["name"]}
    try:
        full, spec_only, body, err = build(text, task)
        if err:
            rec["status"] = "invalid:" + err
            return rec
        spec = harness.task_func(task)
        name = task["name"]
        sm = vs.Summary(body, name, assume_requires=[c for c in spec.contracts if c.kind == "requires"],
                        time_limit=60.0)
        d = sm.to_dict(confirm=True)
        rec["status"] = d["status"]
        if d["status"] != "ok":
            rec["reason"] = d.get("reason")
            return rec
        rec["summary"] = d
        rec["text"] = vs.text_summary(d)
        ens = [c for c in spec.contracts if c.kind == "ensures"]
        rec["spec"] = vs.jsonable(sm.check_ensures(ens, run_prog=spec_only)) if ens else {"verdict": "NO_ENSURES"}
        rec["soundness"] = soundness(sm, body, task, d)
    except Exception as e:  # an analyser crash is recorded, never hidden
        rec["status"] = "crash"
        rec["reason"] = f"{type(e).__name__}: {e}"
    finally:
        rec["seconds"] = round(time.time() - t0, 2)
    return rec


HARD_LIMIT_S = 300


def verdict(text, task, time_limit=10.0):
    """Spec check only (used as a GRPO reward): {"verdict": PROVED/REFUTED/UNKNOWN/NO_ENSURES/INVALID, ...}."""
    full, spec_only, body, err = build(text, task)
    if err:
        return {"verdict": "INVALID", "reason": err}
    spec = harness.task_func(task)
    ens = [c for c in spec.contracts if c.kind == "ensures"]
    if not ens:
        return {"verdict": "NO_ENSURES"}
    sm = vs.Summary(body, task["name"], assume_requires=[c for c in spec.contracts if c.kind == "requires"],
                    time_limit=time_limit)
    if sm.status != "ok":
        return {"verdict": "UNKNOWN", "reason": sm.status}
    return {"verdict": sm.check_ensures(ens, run_prog=spec_only)["verdict"]}


def verdicts_isolated(jobs, workers=24, hard_limit_s=25):
    """jobs: [(text, task)] -> [verdict dict], each computed in its own process (libz3 can segfault)."""
    def one(job):
        text, task = job
        try:
            p = subprocess.run([sys.executable, __file__, "--verdict"], input=json.dumps({"text": text, "task": task}),
                               capture_output=True, text=True, timeout=hard_limit_s)
            lines = [l for l in p.stdout.splitlines() if l.startswith("{")]
            if p.returncode == 0 and lines:
                return json.loads(lines[-1])
            return {"verdict": "UNKNOWN", "reason": f"exit code {p.returncode}"}
        except subprocess.TimeoutExpired:
            return {"verdict": "UNKNOWN", "reason": "timeout"}
    with ThreadPoolExecutor(workers) as pool:
        return list(pool.map(one, jobs))


def run_isolated(job):
    """Analyse one program in its own process: libz3 can segfault, and a hung query must not block the run."""
    key, text, task = job
    t0 = time.time()
    try:
        p = subprocess.run([sys.executable, __file__, "--one"], input=json.dumps({"key": key, "text": text,
                                                                                  "task": task}),
                           capture_output=True, text=True, timeout=HARD_LIMIT_S)
        lines = [l for l in p.stdout.splitlines() if l.startswith("{")]
        if p.returncode == 0 and lines:
            return json.loads(lines[-1])
        why = f"process exit code {p.returncode}" + (" (segfault in z3)" if p.returncode == -11 else "")
        return {"key": key, "task": task["name"], "status": "crash", "reason": why,
                "seconds": round(time.time() - t0, 2)}
    except subprocess.TimeoutExpired:
        return {"key": key, "task": task["name"], "status": "budget", "reason": f"wall-clock limit ({HARD_LIMIT_S} s)",
                "seconds": HARD_LIMIT_S}


def in_interval(x, lo, hi):
    if lo == "+inf":
        return False
    return (lo in (None, "-inf") or x >= lo) and (hi in (None, "+inf") or x <= hi)


def soundness(sm, body, task, d):
    """Every test run of the body must lie inside the summary."""
    out = {"runs": 0, "checked": 0, "violations": [], "inconclusive": 0, "unmodelled": 0}
    names = [p for p, _ in sm.f.params]
    reported = {(e["kind"], e["line"]) for e in d["errors"]}
    for t in task["tests"]:
        args = t["args"]
        o = vs.run_outcome(body, task["name"], args)
        out["runs"] += 1
        if o["kind"] in (None,):
            v = o["result"]
            r = d["result"]
            bad = []
            if r.get("reachable") is False:
                bad.append("returned although the summary says it never returns")
            elif r["type"] == "int" and not in_interval(v, *r["range"]):
                bad.append(f"result {v} outside {r['range']}")
            elif r["type"] == "bool" and v not in r["values"]:
                bad.append(f"result {v} not in {r['values']}")
            elif r["type"] == "list[int]":
                if not in_interval(len(v), *r["len"]):
                    bad.append(f"len {len(v)} outside {r['len']}")
                if any(not in_interval(x, *r["elements"]) for x in v):
                    bad.append(f"element outside {r['elements']}")
            env = dict(zip(names, args))
            env["result"] = v
            for rel in d.get("relations", []):
                try:
                    if not eval(rel, {"len": len}, env):
                        bad.append(f"relation {rel} false")
                except Exception as e:
                    bad.append(f"relation {rel}: {e}")
            adm = sm.admits(args, result=v)
        elif o["kind"] in vs.MODELLED_ERRORS:
            bad = []
            if (o["kind"], o.get("line")) not in reported:
                bad.append(f"{o['kind']} at line {o.get('line')} not reported")
            adm = sm.admits(args, error=(o["kind"], o.get("line")))
        else:
            out["unmodelled"] += 1
            continue
        out["checked"] += 1
        if adm is False:
            bad.append("relation does not admit this run")
        elif adm is None:
            out["inconclusive"] += 1
        if bad:
            out["violations"].append({"args": args, "outcome": {k: v for k, v in o.items() if k != "message"},
                                      "problems": bad})
    return out


def load_jobs(args):
    tasks = harness.load_tasks()
    by_name = {t["name"]: t for split in ("train", "test") for t in tasks[split]}
    jobs, meta = [], []
    if args.refs:
        for name, t in by_name.items():
            key = "ref:" + name
            jobs.append((key, "```veri\n" + t["ref_veri"] + "\n```", t))
            meta.append({"key": key, "tag": "ref", "task": name, "split": "test" if t in tasks["test"] else "train",
                         "mode": "ref", "passed": True, "outcomes": ["ok"] * len(t["tests"])})
    for tag in args.tags:
        for i, line in enumerate(open(f"results/{tag}_samples.jsonl")):
            r = json.loads(line)
            t = by_name[r["task"]]
            code = harness.extract_code(r["text"], t["name"]) or ""
            key = hashlib.sha1((t["name"] + "\n" + code).encode()).hexdigest()[:16]
            jobs.append((key, r["text"], t))
            g = r["grade"]
            meta.append({"key": key, "tag": tag, "task": t["name"], "mode": r["mode"], "i": i,
                         "parse": g.get("parse"), "check": g.get("check"), "passed": g.get("passed"),
                         "outcomes": g.get("outcomes", [])})
    return jobs, meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--refs", action="store_true")
    ap.add_argument("--tags", nargs="*", default=[])
    ap.add_argument("--name", default=None)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 4))
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    name = args.name or ("refs" if args.refs and not args.tags else "_".join(args.tags) or "refs")
    os.makedirs(OUT_DIR, exist_ok=True)
    jobs, meta = load_jobs(args)
    uniq = {}
    for j in jobs:
        uniq.setdefault(j[0], j)
    todo = list(uniq.values())
    if args.limit:
        todo = todo[:args.limit]
    print(f"{len(jobs)} programs, {len(todo)} distinct, {args.workers} workers", flush=True)
    res = {}
    t0 = time.time()
    with ThreadPoolExecutor(args.workers) as pool:
        for n, rec in enumerate(pool.map(run_isolated, todo), 1):
            res[rec["key"]] = rec
            if n % 50 == 0 or n == len(todo):
                print(f"  {n}/{len(todo)} analysed, {time.time() - t0:.0f} s", flush=True)
    path = f"{OUT_DIR}/{name}.jsonl"
    with open(path, "w") as fh:
        for m in meta:
            if m["key"] in res:
                fh.write(json.dumps({**m, **res[m["key"]], "key": m["key"]}) + "\n")
    report(path)


def report(path):
    rows = [json.loads(l) for l in open(path)]
    from collections import Counter
    st = Counter(r["status"] for r in rows)
    print("status:", dict(st))
    ok = [r for r in rows if r["status"] == "ok"]
    viol = [r for r in ok if r["soundness"]["violations"]]
    runs = sum(r["soundness"]["checked"] for r in ok)
    inc = sum(r["soundness"]["inconclusive"] for r in ok)
    print(f"soundness: {runs} runs checked, {sum(len(r['soundness']['violations']) for r in ok)} violations "
          f"in {len(viol)} programs, {inc} inconclusive")
    print("spec verdicts:", dict(Counter(r["spec"]["verdict"] for r in ok)))
    crash = [r for r in rows if r["status"] == "crash"]
    for r in crash[:5]:
        print("CRASH", r["task"], r["reason"])
    for r in viol[:8]:
        print("VIOLATION", r["task"], r["key"], r["soundness"]["violations"][:2])


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--verdict":
        job = json.loads(sys.stdin.read())
        try:
            print(json.dumps(verdict(job["text"], job["task"])))
        except Exception as e:  # never crash the reward: unknown means no bonus
            print(json.dumps({"verdict": "UNKNOWN", "reason": f"{type(e).__name__}: {e}"}))
    elif len(sys.argv) > 1 and sys.argv[1] == "--one":
        job = json.loads(sys.stdin.read())
        print(json.dumps(analyse((job["key"], job["text"], job["task"]))))
    elif len(sys.argv) > 2 and sys.argv[1] == "--report":
        report(sys.argv[2])
    else:
        main()
