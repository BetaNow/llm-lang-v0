"""Print the model's own contracts per task for one evaluation tag (greedy), and the SFT / non-SFT split."""
import json, sys
import harness, veri

tag = sys.argv[1] if len(sys.argv) > 1 else "rl3"
_all = harness.load_tasks()
_all = _all if isinstance(_all, list) else [t for v in _all.values() for t in v]
tasks = {t["name"]: t for t in _all}
sft = set(json.load(open("runs/sft_warmup/sft_tasks.json")))


def own(text, t):
    code = harness.extract_code(text, t["name"])
    try:
        f = veri.parse(code).funcs[t["name"]]
    except Exception:
        return None
    return [c.text for c in f.contracts if c.text not in set(t["contracts"])]


for split in ("test", "train"):
    print("=====", tag, split)
    agg = {True: [0, 0], False: [0, 0]}
    for line in open(f"results/{tag}_veri_{split}_samples.jsonl"):
        r = json.loads(line)
        t = tasks[r["task"]]
        c = r["contracts"]
        if r["mode"] == "sampled":
            k = r["task"] in sft
            agg[k][1] += 1
            agg[k][0] += c.get("n_result", 0) > 0
            continue
        o = own(r["text"], t)
        if o:
            mark = "SFT" if r["task"] in sft else "   "
            ok = "pass" if r["grade"]["passed"] else "FAIL"
            snd = "sound" if c["sound"] else "UNSOUND"
            print(mark, r["task"], ok, snd, "v3=%.2f" % c.get("score_v3", 0.0), o)
    for k, name in ((True, "SFT tasks"), (False, "non-SFT tasks")):
        if agg[k][1]:
            print("sampled share with result clause, %s: %.2f (%d)" % (name, agg[k][0] / agg[k][1], agg[k][1]))


def attribution(split):
    """For genuine bugs flagged by an ensures violation: re-run with the specification contracts only.
    If the run then gives a silent wrong answer, the model's OWN clause is what caught the bug."""
    from collections import Counter
    c = Counter()
    for line in open(f"results/{tag}_veri_{split}_samples.jsonl"):
        r = json.loads(line)
        g = r["grade"]
        if not g["check"] or all(o == "ok" for o in g["outcomes"]):
            continue
        t = tasks[r["task"]]
        code = harness.extract_code(r["text"], t["name"])
        raw = veri.parse(code)
        for f in raw.funcs.values():
            f.contracts = []
        spec_only = veri.parse(code)
        # the full specification, as the grader enforces it (re-injected even when the model dropped it)
        spec_only.funcs[t["name"]].contracts = list(harness.task_func(t).contracts)
        for test, o in zip(t["tests"], g["outcomes"]):
            if o != "ensures_violation":
                continue
            try:
                out = veri.call(raw, t["name"], veri.copyv(test["args"]), fuel=100_000)
                raw_ok = harness.same_value(out, test["expected"])
            except (veri.VeriError, RecursionError):
                raw_ok = False
            if raw_ok:
                continue  # false alarm
            try:
                veri.call(spec_only, t["name"], veri.copyv(test["args"]), fuel=100_000)
                c["own_clause"] += 1
            except veri.VeriError as e:
                c["spec_clause" if "ensures" in str(type(e).__name__).lower() or "ensures" in str(e) else "spec_other"] += 1
            except RecursionError:
                c["spec_other"] += 1
    return dict(c)


for split in ("test", "train"):
    print(tag, split, "genuine bugs flagged by ensures, attributed:", attribution(split))
