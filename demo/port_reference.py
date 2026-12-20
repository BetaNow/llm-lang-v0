"""Reference outcomes of veri.py for test_port.js. Run inside the llm-lang-v0 repository:
       python port_reference.py out.jsonl
One line per distinct program: {task, src, errors, runs: [{args, value} | {args, error}]}."""
import glob, json, os, sys
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0, os.getcwd())
import harness, mutants, veri

D = harness.load_tasks()
T = {t["name"]: t for s in D for t in D[s]}

def run(job):
    name, src = job
    a = veri.analyze(src)
    runs = []
    if a["ok"] and name in a["program"].funcs and len(a["program"].funcs[name].params) == len(T[name]["tests"][0]["args"]):
        for t in T[name]["tests"]:
            try:
                runs.append({"args": t["args"], "value": veri.show(veri.call(a["program"], name, veri.copyv(t["args"]), fuel=20_000))})
            except veri.VeriError as e:
                runs.append({"args": t["args"], "error": [e.kind, e.line, e.message]})
            except Exception as e:  # ill-typed arguments for this signature: not a Veri outcome
                runs.append({"args": t["args"], "skip": type(e).__name__})
    return json.dumps({"task": name, "src": src, "errors": [[e["kind"], e["line"], e["message"]] for e in a["errors"]], "runs": runs})

if __name__ == "__main__":
    jobs = {}
    for p in sorted(glob.glob("results/*_samples.jsonl")):
        if "_py_" not in p:
            for l in open(p):
                r = json.loads(l)
                c = harness.extract_code(r["text"], r["task"])
                if c: jobs[(r["task"], c)] = 1
    for n, t in T.items():
        for m in [t["ref_veri"], *mutants.body_mutants(t["ref_veri"])]: jobs[(n, m)] = 1
    with ProcessPoolExecutor() as ex, open(sys.argv[1], "w") as fh:
        for l in ex.map(run, jobs, chunksize=32): fh.write(l + "\n")
    print(len(jobs), "programs")
