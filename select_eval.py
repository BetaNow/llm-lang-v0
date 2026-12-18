"""v3 step 1: verifier-guided selection among the n=8 saved samples (no new generation, no training).

    python select_eval.py                       # -> results/v3_select.json, results/v3_select_cands.jsonl
    python select_eval.py --report              # tables only, from the saved candidates file

For every model and test task, the 8 sampled programs saved by evaluate.py are the candidates. A selection
rule picks one program per task using only what exists at generation time; the hidden tests are used only to
grade the pick. Ties are broken uniformly at random and we report the exact expectation over that choice
(the mean pass of the tied candidates), not one random draw. Log-probabilities were not saved with the
samples, so no rule uses them.

Information each rule may use:
  static     parse + type check + the v2 static verdict against the task's specification (no execution)
  generated  the static information, plus running the candidates on K generated inputs that satisfy the
             task's `requires` (drawn at random from the parameter types, disjoint from every test input;
             no expected outputs: only crashes, contract violations and agreement between candidates)
  examples   the visible examples of the prompt (2-3 input/output pairs, also part of the graded tests)
  oracle     the hidden tests (upper bound: pass@8)
"""
from __future__ import annotations

import argparse
import json
import random
import subprocess
import sys
import tempfile
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor

import harness
import veri
from static_report import spec_strength

K_INPUTS = 16
FUEL = 100_000
B = 10_000
VERI_MODELS = [("Base", "v1_base_veri_test", "results/static/v2_test.jsonl"),
               ("Run 1", "v1_rl_veri_test", "results/static/v2_test.jsonl"),
               ("Run 3", "v1_rl3_veri_test", "results/static/v2_test.jsonl"),
               ("Run 4c", "v1_rl4c_veri_test", "results/static/v2_test.jsonl"),
               ("Run 5", "v2_rl5_veri_test", "results/static/v2_rl5_test.jsonl")]
PY_MODEL = ("Python base", "v1_base_py_test")
OUT_CANDS = "results/v3_select_cands.jsonl"
OUT_JSON = "results/v3_select.json"

# ---------------------------------------------------------------------------
# Generated inputs
# ---------------------------------------------------------------------------


def _int(rng):
    r = rng.random()
    if r < 0.4:
        return rng.randint(-3, 12)
    if r < 0.65:
        return rng.randint(0, 40)
    if r < 0.85:
        return rng.randint(0, 300)
    return rng.randint(-100, 5000)


def _list(rng):
    n = rng.choice([0, 1, 2, 3, 4, 5, 6, 8])
    lo, hi = rng.choice([(-5, 5), (0, 9), (-20, 20), (0, 3)])
    xs = [rng.randint(lo, hi) for _ in range(n)]
    if rng.random() < 0.3:
        xs.sort()
    return xs


def _value(t, rng):
    if t == veri.BOOL:
        return rng.random() < 0.5
    if t == veri.INT:
        return _int(rng)
    return _list(rng)


def _dummy(t):
    return False if t == veri.BOOL else (0 if t == veri.INT else [])


def gen_inputs(task, k=K_INPUTS, seed=0, tries=40_000):
    """k distinct argument lists that satisfy the task's `requires`, none equal to a test input."""
    rng = random.Random(f"{seed}:{task['name']}")
    f = harness.task_func(task)
    reqs = [c for c in task["contracts"] if c.startswith("requires ")]
    stub = harness.make_stub(task, reqs)
    seen = {json.dumps(t["args"]) for t in task["tests"]}
    out = []
    for _ in range(tries):
        args = [_value(t, rng) for _, t in f.params]
        key = json.dumps(args)
        if key in seen:
            continue
        seen.add(key)
        if harness.stub_accepts(stub, task, args, _dummy(f.ret)):
            out.append(args)
            if len(out) == k:
                break
    return out


# ---------------------------------------------------------------------------
# Running candidates
# ---------------------------------------------------------------------------


def compile_veri(text, task):
    """The program as grade_veri runs it (specification contracts added), or None if it does not check."""
    code = harness.extract_code(text, task["name"])
    if code is None:
        return None
    try:
        prog = veri.parse(code)
    except (veri.VeriError, RecursionError):
        return None
    spec = harness.task_func(task)
    f = prog.funcs.get(task["name"])
    if f is None or f.params != spec.params or f.ret != spec.ret:
        return None
    have = {c.text for c in f.contracts}
    f.contracts = f.contracts + [c for c in spec.contracts if c.text not in have]
    if veri.check(prog):
        return None
    return prog


def run_veri(prog, task, inputs):
    outs = []
    for args in inputs:
        try:
            outs.append(["ok", veri.show(veri.call(prog, task["name"], veri.copyv(args), fuel=FUEL))])
        except veri.VeriError as e:
            outs.append(["err", e.kind])
        except RecursionError:
            outs.append(["err", "recursion_limit"])
    return outs


PY_RUNNER = r'''
import json, signal, sys, copy
data = json.load(sys.stdin)
out = {"compile": None, "outs": []}
ns = {}
def alarm(*a):
    raise TimeoutError()
signal.signal(signal.SIGALRM, alarm)
try:
    signal.alarm(5)
    exec(compile(data["code"], "<model>", "exec"), ns)
    signal.alarm(0)
    fn = ns[data["name"]]
except BaseException as e:
    out["compile"] = type(e).__name__
    print(json.dumps(out)); sys.exit(0)
for args in data["inputs"]:
    try:
        signal.alarm(2)
        r = fn(*copy.deepcopy(args))
        signal.alarm(0)
        try:
            out["outs"].append(["ok", json.loads(json.dumps(r))])
        except Exception:
            out["outs"].append(["ok", repr(r)])
    except TimeoutError:
        out["outs"].append(["err", "timeout"])
    except BaseException as e:
        signal.alarm(0)
        out["outs"].append(["err", type(e).__name__])
print(json.dumps(out))
'''


def run_py(text, task, inputs):
    """(defines_function, [[status, value]]) for a Python candidate, in an isolated subprocess."""
    code = harness.extract_code(text, task["name"])
    if code is None:
        return False, []
    payload = json.dumps({"code": code, "name": task["name"], "inputs": inputs})
    with tempfile.TemporaryDirectory() as d:
        try:
            p = subprocess.run([sys.executable, "-I", "-c", PY_RUNNER], input=payload, capture_output=True,
                               text=True, timeout=120, cwd=d)
            out = json.loads(p.stdout.strip().split("\n")[-1])
        except Exception:
            return False, []
    if out["compile"]:
        return False, []
    return True, out["outs"]


def type_ok(v, t):
    if t == veri.BOOL:
        return isinstance(v, bool)
    if t == veri.INT:
        return isinstance(v, int) and not isinstance(v, bool)
    return isinstance(v, list) and all(isinstance(x, int) and not isinstance(x, bool) for x in v)


def py_spec_ok(task, inputs, outs):
    """Python counterpart of the Veri run-time contract check: no exception, the declared return type, and
    the specification's contracts (evaluated by the Veri interpreter) accept every output."""
    f = harness.task_func(task)
    stub = harness.make_stub(task, task["contracts"])
    if len(outs) != len(inputs):
        return False
    for args, (st, v) in zip(inputs, outs):
        if st != "ok" or not type_ok(v, f.ret) or not harness.stub_accepts(stub, task, args, v):
            return False
    return True


# ---------------------------------------------------------------------------
# Candidate records
# ---------------------------------------------------------------------------


def static_tier(s):
    """0 PROVED, 1 UNKNOWN or no ensures and no possible error, 2 possible (unconfirmed) run-time error,
    3 REFUTED or a confirmed error, 4 does not parse or type-check."""
    if s.get("status") != "ok":
        return 4
    errs = s["summary"]["errors"]
    v = s["spec"]["verdict"]
    if v == "REFUTED" or any(e.get("confirmed") for e in errs):
        return 3
    if v == "PROVED":
        return 0
    return 2 if errs else 1


def veri_job(job):
    task, samples, statics = job
    inputs = gen_inputs(task)
    examples = task["tests"][: task["n_examples"]]
    rows = []
    for i, (smp, st) in enumerate(zip(samples, statics)):
        prog = compile_veri(smp["text"], task)
        r = {"task": task["name"], "i": i, "passed": smp["grade"]["passed"], "tier": static_tier(st),
             "valid": prog is not None, "n_inputs": len(inputs)}
        if prog is not None:
            outs = run_veri(prog, task, inputs)
            r["sig"] = json.dumps(outs)
            r["dyn_ok"] = all(o[0] == "ok" for o in outs)
            ex = run_veri(prog, task, [e["args"] for e in examples])
            r["ex_ok"] = all(o == ["ok", veri.show(e["expected"])] for o, e in zip(ex, examples))
        rows.append(r)
    return rows


def py_job(job):
    task, samples = job
    inputs = gen_inputs(task)
    examples = task["tests"][: task["n_examples"]]
    f = harness.task_func(task)
    rows = []
    for i, smp in enumerate(samples):
        ok, outs = run_py(smp["text"], task, inputs)
        r = {"task": task["name"], "i": i, "passed": smp["grade"]["passed"], "valid": ok, "n_inputs": len(inputs)}
        if ok:
            r["sig"] = json.dumps(outs)
            r["dyn_ok"] = py_spec_ok(task, inputs, outs)
            _, ex = run_py(smp["text"], task, [e["args"] for e in examples])
            r["ex_ok"] = len(ex) == len(examples) and all(
                o[0] == "ok" and type_ok(o[1], f.ret) and harness.same_value(o[1], e["expected"])
                for o, e in zip(ex, examples))
        rows.append(r)
    return rows


def build(workers):
    tasks = {t["name"]: t for t in harness.load_tasks()["test"]}
    jobs, labels = [], []
    for label, tag, spath in VERI_MODELS:
        samples = [json.loads(l) for l in open(f"results/{tag}_samples.jsonl")]
        statics = [json.loads(l) for l in open(spath)]
        statics = [s for s in statics if s.get("tag") == tag]
        assert len(samples) == len(statics) and all(
            a["task"] == b["task"] and a["mode"] == b["mode"] for a, b in zip(samples, statics)), tag
        by = defaultdict(list)
        for a, b in zip(samples, statics):
            if a["mode"] == "sampled":
                by[a["task"]].append((a, b))
        for name, pairs in by.items():
            jobs.append((veri_job, (tasks[name], [p[0] for p in pairs], [p[1] for p in pairs])))
            labels.append(label)
    label, tag = PY_MODEL
    by = defaultdict(list)
    for l in open(f"results/{tag}_samples.jsonl"):
        a = json.loads(l)
        if a["mode"] == "sampled":
            by[a["task"]].append(a)
    for name, smps in by.items():
        jobs.append((py_job, (tasks[name], smps)))
        labels.append(label)
    with ProcessPoolExecutor(workers) as ex:
        futs = [ex.submit(fn, arg) for fn, arg in jobs]
        with open(OUT_CANDS, "w") as fh:
            for lab, fu in zip(labels, futs):
                for r in fu.result():
                    r["model"] = lab
                    fh.write(json.dumps(r) + "\n")


# ---------------------------------------------------------------------------
# Selection rules: each returns the expected pass (0..1) of the pick for one task
# ---------------------------------------------------------------------------


def mean_pass(cs):
    return sum(c["passed"] for c in cs) / len(cs)


def first_nonempty(*sets):
    for s in sets:
        if s:
            return s
    raise ValueError("no candidates")


def vote(cs):
    """Largest cluster of identical behaviour on the generated inputs; ties between clusters at random."""
    cl = defaultdict(list)
    for c in cs:
        cl[c["sig"]].append(c)
    best = max(len(v) for v in cl.values())
    tied = [v for v in cl.values() if len(v) == best]
    return sum(mean_pass(v) for v in tied) / len(tied)


def vote_or_random(pool, cs):
    return vote(pool) if pool else mean_pass(cs)


def best_tier(cs):
    t = min(c["tier"] for c in cs)
    return [c for c in cs if c["tier"] == t]


def _static_ok(cs):
    return [c for c in cs if c["tier"] <= 2]


def _static_dyn_ok(cs):
    return [c for c in cs if c["tier"] <= 2 and c.get("dyn_ok")]


RANDOM = "random sample (pass@1)"
VERI_RULES = {
    RANDOM: ("none", mean_pass),
    "static: rank by verdict": ("static", lambda cs: mean_pass(best_tier(cs))),
    "static: drop invalid/REFUTED, random": ("static", lambda cs: mean_pass(first_nonempty(_static_ok(cs), cs))),
    "generated: majority vote": ("generated", lambda cs: vote_or_random([c for c in cs if c["valid"]], cs)),
    "generated: static filter + no run-time error, random": (
        "generated", lambda cs: mean_pass(first_nonempty(_static_dyn_ok(cs), _static_ok(cs), cs))),
    "generated: static filter + no error + vote": (
        "generated", lambda cs: vote_or_random(_static_dyn_ok(cs) or _static_ok(cs), cs)),
    "examples: pass visible examples, then rank by verdict": (
        "examples", lambda cs: mean_pass(best_tier(first_nonempty([c for c in cs if c.get("ex_ok")], cs)))),
    "oracle (pass@8)": ("oracle", lambda cs: float(any(c["passed"] for c in cs))),
}


def _py_valid(cs):
    return [c for c in cs if c["valid"]]


PY_RULES = {
    RANDOM: ("none", mean_pass),
    "static: defines the function, random": ("static", lambda cs: mean_pass(first_nonempty(_py_valid(cs), cs))),
    "generated: majority vote": ("generated", lambda cs: vote_or_random(_py_valid(cs), cs)),
    "generated: spec check at run time, random": ("generated", lambda cs: mean_pass(first_nonempty(
        [c for c in cs if c.get("dyn_ok")], _py_valid(cs), cs))),
    "generated: spec check at run time + vote": ("generated", lambda cs: vote_or_random(
        [c for c in cs if c.get("dyn_ok")] or _py_valid(cs), cs)),
    "examples: pass visible examples, random": ("examples", lambda cs: mean_pass(first_nonempty(
        [c for c in cs if c.get("ex_ok")], _py_valid(cs), cs))),
    "oracle (pass@8)": ("oracle", lambda cs: float(any(c["passed"] for c in cs))),
}
# rules compared across languages: (Veri rule, Python rule) using the same kind of information
PAIRED = [(RANDOM, RANDOM),
          ("static: rank by verdict", "static: defines the function, random"),
          ("generated: majority vote", "generated: majority vote"),
          ("generated: static filter + no error + vote", "generated: spec check at run time + vote"),
          ("examples: pass visible examples, then rank by verdict", "examples: pass visible examples, random"),
          ("oracle (pass@8)", "oracle (pass@8)")]

# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------


def boot(vals, tasks, rng):
    pt = sum(vals[t] for t in tasks) / len(tasks)
    sims = sorted(sum(vals[t] for t in s) / len(s) for s in
                  ([rng.choice(tasks) for _ in tasks] for _ in range(B)))
    return {"mean": round(pt, 4), "lo": round(sims[int(0.025 * B)], 4), "hi": round(sims[int(0.975 * B)], 4)}


def report():
    rows = [json.loads(l) for l in open(OUT_CANDS)]
    strength = spec_strength()
    test = [t["name"] for t in harness.load_tasks()["test"]]
    subsets = {"all": test, "strong": [t for t in test if strength[t] == "strong"],
               "weak": [t for t in test if strength[t] == "weak"]}
    by = defaultdict(lambda: defaultdict(list))
    for r in rows:
        by[r["model"]][r["task"]].append(r)
    out = {"k_inputs": K_INPUTS, "n_inputs_per_task": {}, "subset_sizes": {k: len(v) for k, v in subsets.items()},
           "models": {}, "veri_vs_python": {}}
    for r in rows:
        out["n_inputs_per_task"][r["task"]] = r["n_inputs"]
    values = {}
    for model, per in by.items():
        rules = PY_RULES if model == PY_MODEL[0] else VERI_RULES
        vals = {name: {t: fn(per[t]) for t in test} for name, (_, fn) in rules.items()}
        values[model] = vals
        res = {}
        for name, (info, _) in rules.items():
            rng = random.Random(0)
            res[name] = {"uses": info}
            for sub, ts in subsets.items():
                res[name][sub] = boot(vals[name], ts, rng)
                if name != RANDOM:
                    d = {t: vals[name][t] - vals[RANDOM][t] for t in ts}
                    res[name][sub + "_vs_random"] = boot(d, ts, rng)
        out["models"][model] = res
    pyv = values[PY_MODEL[0]]
    for model, _, _ in VERI_MODELS:
        for vname, pname in PAIRED:
            d = {t: values[model][vname][t] - pyv[pname][t] for t in test}
            out["veri_vs_python"][f"{model} | {vname} || {pname}"] = boot(d, test, random.Random(0))
    with open(OUT_JSON, "w") as fh:
        json.dump(out, fh, indent=1)
    few = {t: n for t, n in out["n_inputs_per_task"].items() if n < K_INPUTS}
    print(f"generated inputs: {K_INPUTS} per task; tasks with fewer: {few}")
    pct = lambda b: f"{100 * b['mean']:5.1f} [{100 * b['lo']:5.1f}, {100 * b['hi']:5.1f}]"
    for model, res in out["models"].items():
        print(f"== {model}")
        for name, r in res.items():
            line = f"  {name:54s} all {pct(r['all'])}  strong {pct(r['strong'])}  weak {pct(r['weak'])}"
            if "all_vs_random" in r:
                d = r["all_vs_random"]
                line += f"  vs random {100 * d['mean']:+5.1f} [{100 * d['lo']:+5.1f}, {100 * d['hi']:+5.1f}]"
            print(line)
    print("== Veri minus Python base, same kind of information (paired over tasks)")
    for k, d in out["veri_vs_python"].items():
        print(f"  {k}: {100 * d['mean']:+5.1f} [{100 * d['lo']:+5.1f}, {100 * d['hi']:+5.1f}]")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--models", nargs="*", default=None,
                    help="Veri candidates as Label=tag=static_jsonl (default: the saved samples of step 1)")
    ap.add_argument("--name", default="v3_select", help="output prefix in results/")
    a = ap.parse_args()
    if a.models:
        VERI_MODELS[:] = [tuple(m.split("=", 2)) for m in a.models]
    OUT_CANDS, OUT_JSON = f"results/{a.name}_cands.jsonl", f"results/{a.name}.json"
    if not a.report:
        build(a.workers)
    report()
