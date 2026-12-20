"""Does Z3 agree with the browser's "accepted"?  Run inside the llm-lang-v0 repository (needs z3):
       python check_cheats.py cheats.jsonl          (cheats.jsonl is written by test_cheat.js)
REFUTED = Z3 found an input where the contract rejects the program, so the page's claim was wrong."""
import json, os, sys
from collections import Counter
sys.path.insert(0, os.getcwd())
import harness, static_eval

T = {t["name"]: t for s in harness.load_tasks().values() for t in s}
rows = [json.loads(l) for l in open(sys.argv[1])]
for r, v in zip(rows, static_eval.verdicts_isolated([("```veri\n" + r["src"] + "\n```", T[r["task"]]) for r in rows], workers=20)):
    r["verdict"] = v["verdict"]
print(len(rows), dict(Counter(r["verdict"] for r in rows)))
for k in sorted({r["kind"] for r in rows}): print(" ", k, dict(Counter(r["verdict"] for r in rows if r["kind"] == k)))
for r in rows:
    if r["verdict"] in ("REFUTED", "INVALID"): print("---", r["verdict"], r["kind"], r["src"], sep="\n")
