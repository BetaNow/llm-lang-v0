"""Bootstrap confidence intervals over TASKS (the unit that was sampled when the benchmark was written).

python stats.py v1_base_veri_test v1_rl_veri_test ...  -> results/v1_stats.json and a printed table

For each evaluation tag: greedy and sampled pass@1, and for Veri the contract metrics (share of programs
with an own clause on `result`, silent wrong outputs rejected, i.e. mean score_v3). Each metric is first
averaged per task, then tasks are resampled with replacement (10,000 times); the interval is the 2.5-97.5
percentile. Subsets: v0 test tasks vs new v1 test tasks, and measured specification strength.
Paired differences (same tasks, two tags) use the same resampled task sets."""
import json
import random
import sys
from collections import defaultdict

import harness

B = 10_000


def per_task(tag):
    """{task: {metric: value}} averaged over that task's samples."""
    acc = defaultdict(lambda: defaultdict(list))
    for line in open(f"results/{tag}_samples.jsonl"):
        r = json.loads(line)
        a = acc[r["task"]]
        a[r["mode"] + "_pass"].append(1.0 if r["grade"]["passed"] else 0.0)
        c = r.get("contracts")
        if c is not None and r["mode"] == "sampled":
            a["result_clause"].append(1.0 if c.get("n_result", 0) > 0 else 0.0)
            a["wrong_output_rejection"].append(float(c.get("score_v3", 0.0)))
    return {t: {k: sum(v) / len(v) for k, v in a.items()} for t, a in acc.items()}


def boot(values_by_task, tasks, rng):
    tasks = [t for t in tasks if t in values_by_task]
    if not tasks:
        return None
    point = sum(values_by_task[t] for t in tasks) / len(tasks)
    sims = []
    for _ in range(B):
        s = [values_by_task[rng.choice(tasks)] for _ in tasks]
        sims.append(sum(s) / len(s))
    sims.sort()
    return {"mean": round(point, 4), "lo": round(sims[int(0.025 * B)], 4), "hi": round(sims[int(0.975 * B)], 4),
            "n_tasks": len(tasks)}


def paired(a, b, metric, tasks, rng):
    """Difference b - a on the tasks both have, with a paired bootstrap."""
    common = [t for t in tasks if t in a and t in b and metric in a[t] and metric in b[t]]
    d = {t: b[t][metric] - a[t][metric] for t in common}
    return boot(d, common, rng)


def subsets(split="test"):
    d = harness.load_tasks()
    bank = harness.load_wrong_outputs()
    ts = d[split]
    return {
        "all": [t["name"] for t in ts],
        "v0_tasks": [t["name"] for t in ts if t.get("version", "v0") == "v0"],
        "new_tasks": [t["name"] for t in ts if t.get("version") == "v1"],
        "strong_spec": [t["name"] for t in ts if not bank.get(t["name"])],
        "weak_spec": [t["name"] for t in ts if bank.get(t["name"])],
        "spec_gives_answer": [t["name"] for t in ts if gives_answer(t)],
    }


def gives_answer(task) -> bool:
    """A specification clause `ensures result == <expression without result>` is a complete, executable
    answer: the model can return that expression."""
    for c in task["contracts"]:
        if c.startswith("ensures result == "):
            rhs = c[len("ensures result == "):]
            if not harness.RESULT_RE.search(rhs) and " or " not in rhs and " and " not in rhs:
                return True
    return False


def main(tags, pairs=(), out_path=None):
    rng = random.Random(0)
    split = tags[0].rsplit("_", 1)[1]
    assert all(t.rsplit("_", 1)[1] == split for t in tags), "one split per call"
    sub = subsets(split)
    out = {"subsets": {k: len(v) for k, v in sub.items()}, "tags": {}, "pairs": {}}
    data = {tag: per_task(tag) for tag in tags}
    for tag in tags:
        pt = data[tag]
        res = {}
        for metric in ("greedy_pass", "sampled_pass", "result_clause", "wrong_output_rejection"):
            if not any(metric in v for v in pt.values()):
                continue
            vals = {t: v[metric] for t, v in pt.items() if metric in v}
            res[metric] = {s: boot(vals, names, rng) for s, names in sub.items()}
        out["tags"][tag] = res
        g, s_ = res["greedy_pass"]["all"], res["sampled_pass"]["all"]
        line = f"{tag:28s} greedy {100*g['mean']:5.1f} [{100*g['lo']:4.1f}, {100*g['hi']:4.1f}]  " \
               f"sampled {100*s_['mean']:5.1f} [{100*s_['lo']:4.1f}, {100*s_['hi']:4.1f}]"
        if "wrong_output_rejection" in res:
            w = res["wrong_output_rejection"]["all"]
            rc = res["result_clause"]["all"]
            line += f"  result-clause {100*rc['mean']:4.1f}  rejection {100*w['mean']:4.1f} [{100*w['lo']:4.1f}, {100*w['hi']:4.1f}]"
        print(line)
    for a, b in pairs:
        for metric in ("greedy_pass", "sampled_pass", "wrong_output_rejection"):
            r = paired(data[a], data[b], metric, sub["all"], rng)
            if r:
                out["pairs"][f"{b} - {a}: {metric}"] = r
                print(f"  {b} - {a} [{metric}]: {100*r['mean']:+.1f} [{100*r['lo']:+.1f}, {100*r['hi']:+.1f}]")
    name = tags[0].split("_")[0]
    with open(out_path or f"results/{name}_stats.json", "w") as fh:
        json.dump(out, fh, indent=1)


if __name__ == "__main__":
    args = sys.argv[1:]
    out = next((a[len("--out="):] for a in args if a.startswith("--out=")), None)  # default: results/<prefix>_stats.json
    args = [a for a in args if not a.startswith("--out=")]
    tags = [a for a in args if ":" not in a]
    pairs = [tuple(a.split(":")) for a in args if ":" in a]
    main(tags, pairs, out)
