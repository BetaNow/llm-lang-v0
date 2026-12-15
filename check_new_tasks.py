"""Check one v1 task module in isolation: python check_new_tasks.py tasks_v1_arith

For every task: the Veri reference parses and type-checks, random inputs respect the preconditions,
Python and Veri references agree on every test, the specification contracts hold (tasks.build does
all of this). Then the MEASURED specification strength: "strong" if the specification contracts reject
every wrong output in the task's bank (mutant outputs and perturbed expected outputs), "weak" otherwise.
The author's `spec` label must match the measured one."""
import importlib
import json
import re
import sys
import types

# The other two v1 modules may be mid-edit by someone else: stub them out and read their names as text.
target = sys.argv[1]
others = set()
for m in ("tasks_v1_arith", "tasks_v1_cond", "tasks_v1_list"):
    if m != target:
        sys.modules[m] = types.SimpleNamespace(TASKS=[])
        others |= set(re.findall(r'^T\("([a-z_0-9]+)"', open(m + ".py").read(), re.M))

import tasks  # noqa: E402
import mutants  # noqa: E402

mod = importlib.import_module(target)
v0d = json.load(open("data/tasks_v0.json"))
v0 = {t["name"] for t in v0d["train"] + v0d["test"]}
clash = [t["name"] for t in mod.TASKS if t["name"] in v0 | others]
assert not clash, f"name already used: {clash}"
tasks.TASKS = list(mod.TASKS)
built = tasks.build()
bad = 0
for t in built:
    bank = mutants.wrong_output_bank(t)
    measured = "weak" if bank else "strong"
    flag = "" if measured == t["spec_intent"] else "   <-- MISMATCH"
    bad += bool(flag)
    print(f"{t['name']:28s} {t['cat']:6s} tests={len(t['tests']):2d} intent={t['spec_intent']:6s} "
          f"measured={measured:6s} bank={len(bank):2d}{flag}")
from collections import Counter
print(f"\n{len(built)} tasks OK; intent: {Counter(t['spec_intent'] for t in built)}; mismatches: {bad}")
