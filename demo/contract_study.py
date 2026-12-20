"""How many benchmark contracts accept a WRONG program? Source of the bar chart on the demo page.

    python demo/contract_study.py          (from the repository root; needs z3; writes results/contract_study.json)

Three sources of wrong programs: one-line programs, the reference solution with one small change, and every
Veri program our models generated. A contract is broken when a program that fails a task test is never
rejected on those tests and Z3 proves that it satisfies the contract.
"""
import sys, os, json, glob, hashlib, time
sys.path.insert(0, os.getcwd())
from collections import defaultdict, Counter
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor
import harness, veri, mutants, static_eval as se, veri_summary as vs
OUT = "results/contract_study.json"
CAP = 40
D = harness.load_tasks(); T = {t["name"]: t for s in D for t in D[s]}
SPLIT = {t["name"]: s for s in D for t in D[s]}
LIMIT = int(sys.argv[1]) if len(sys.argv) > 1 else 0

def trivial(task):
    f = harness.task_func(task); outs = []
    ps = [p for p, ty in f.params if str(ty) == str(f.ret)]
    outs += ps
    r = f.ret[0]
    outs += {"int": ["0", "1", "-1"], "bool": ["True", "False"]}.get(r, ["[]", "[0]"])
    if r == "int": outs += [f"len({p})" for p, ty in f.params if "list" in str(ty)]
    return [task["header"] + f"\n    return {e}" for e in outs]

def test_run(job):
    """-> 'invalid' | 'right' | 'rejected' (an error on some test) | 'silent' (no error anywhere, wrong somewhere)"""
    src, name, text = job; task = T[name]
    try:
        full, spec_only, body, err = se.build(text, task)
        if err: return "invalid"
        wrong = False; rejected = False
        for t in task["tests"]:
            o = vs.run_outcome(spec_only, name, t["args"])
            if o["kind"] is not None: rejected = True
            elif not harness.same_value(o["result"], t["expected"]): wrong = True
        return "rejected" if rejected else ("silent" if wrong else "right")
    except Exception as e:
        return "crash:" + type(e).__name__

def prove(group):
    (src, name), texts = group
    n = Counter(); t0 = time.time(); hit = None
    for x in texts[:CAP]:
        v = se.verdicts_isolated([(x, T[name])], workers=1)[0]["verdict"]; n[v] += 1
        if v in ("PROVED", "NO_ENSURES"): hit = x; break
    return {"src": src, "task": name, "verdicts": dict(n), "hit": hit, "cands": len(texts), "sec": round(time.time()-t0, 1)}

def main():
    names = sorted(T)[:LIMIT] if LIMIT else sorted(T)
    jobs = {}
    freq = Counter()
    nfiles = 0
    for p in sorted(glob.glob("results/*_samples.jsonl")):
        if "_py_" in p: continue
        nfiles += 1
        for l in open(p):
            r = json.loads(l)
            if r["task"] not in names: continue
            c = harness.extract_code(r["text"], r["task"])
            if not c: continue
            k = ("llm", r["task"], "```veri\n" + c.strip("\n") + "\n```"); jobs[k] = 1; freq[k] += 1
    for n in names:
        for m in set(mutants.body_mutants(T[n]["ref_veri"])): jobs[("mutant", n, "```veri\n" + m + "\n```")] = 1
        for m in trivial(T[n]): jobs[("trivial", n, "```veri\n" + m + "\n```")] = 1
        jobs[("ref", n, "```veri\n" + T[n]["ref_veri"] + "\n```")] = 1
    jobs = list(jobs); t0 = time.time()
    with ProcessPoolExecutor(20) as ex: res = list(ex.map(test_run, jobs, chunksize=16))
    print(f"{nfiles} files, {len(jobs)} distinct programs, tested in {time.time()-t0:.0f}s", flush=True)
    for s in ("ref", "llm", "mutant", "trivial"):
        print(s, dict(Counter(r for j, r in zip(jobs, res) if j[0] == s)), flush=True)
    groups = defaultdict(list); distinct = Counter()
    for j, r in zip(jobs, res):
        distinct[(j[0], j[1])] += 1
        if r == "silent": groups[(j[0], j[1])].append(j)
    g = [(k, [x[2] for x in sorted(v, key=lambda x: -freq[x])]) for k, v in groups.items()]
    with ThreadPoolExecutor(20) as ex: pv = list(ex.map(prove, g))
    json.dump({"prove": pv, "silent": {f"{a}|{b}": len(v) for (a, b), v in groups.items()},
               "distinct": {f"{a}|{b}": c for (a, b), c in distinct.items()}, "split": SPLIT},
              open(OUT, "w"))
    print(f"done in {time.time()-t0:.0f}s; capped groups: {sum(p['cands']>CAP and not p['hit'] for p in pv)}")
    bank = harness.load_wrong_outputs()
    ens = {n: any(c.startswith("ensures") for c in T[n]["contracts"]) for n in T}
    cls = lambda n: "no ensures" if not ens[n] else ("weak" if bank[n] else "strong")
    for c in ("weak", "strong", "no ensures"):
        ns = [n for n in names if cls(n) == c]
        print(f"\n== {c}: {len(ns)} tasks ({sum(SPLIT[n]=='test' for n in ns)} test)")
        hits = {}
        for s in ("llm", "mutant", "trivial"):
            sil = {k[1] for k in groups if k[0] == s and k[1] in ns}
            hits[s] = {p["task"] for p in pv if p["src"] == s and p["hit"] and p["task"] in ns}
            print(f"{s:8} silent on all tests: {len(sil):3}   PROVED but wrong: {len(hits[s]):3}  (test split {sum(SPLIT[n]=='test' for n in hits[s])})")
        rules = hits["mutant"] | hits["trivial"]
        print("rules together:", len(rules), "| llm only:", sorted(hits["llm"] - rules), "| rules only:", len(rules - hits["llm"]), "| any:", len(rules | hits["llm"]))
if __name__ == "__main__": main()
