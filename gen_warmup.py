"""Build the run 4 warm-up set WITHOUT hand-written data: the model writes the contracts, a machine filters them.

1. Bodies: for each training task, sample programs from the run 1 adapter (trained by RL only, no data;
   prompt v1) and keep one that passes every test.
2. Contracts: show that program to the BASE model (adapter disabled) and ask for `ensures` clauses that pin
   `result` down; sample many answers and collect every distinct clause.
3. Filter, per clause, with the harness: it must parse and type-check, mention `result`, be sound (the
   reference solution still passes every test with it), and reject some of the task's silent wrong outputs
   (data/wrong_outputs.json). Keep the best clause, plus a second one if it rejects more pairs; a task is kept
   if its clauses reject at least --min_score of its pairs.
4. Target for the warm-up: prompt v3 -> that program, with the specification contracts and the kept clauses.

Only training tasks are used. Tasks whose specification already rejects every wrong output (empty bank) are
skipped: there is nothing for an own contract to catch there.

python gen_warmup.py --out data/warmup_v1.json      (read by sft_warmup.py --data)
"""
from __future__ import annotations

import argparse
import json
import os
import re
import time

os.environ.setdefault("USE_HUB_KERNELS", "NO")

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

import harness
from evaluate import MODEL, generate

ASK = ("Here is a correct Veri function:\n```veri\n{prog}\n```\n\n"
       "Write `ensures` clauses to add to it that state as precisely as possible what `result` must be, "
       "in terms of the parameters. They are checked at run time: they must hold for every correct answer, "
       "and should fail for wrong answers.\n\n"
       + harness.CONTRACT_EXAMPLES +
       "Answer with the `ensures` lines only, in a single ```veri code block.")

ENSURES = re.compile(r"^\s*ensures\s+(.+?)\s*$", re.M)


def with_clauses(prog: str, task, clauses) -> str:
    """Put the specification contracts and `clauses` at the top of the task function, replacing any contract
    lines the program already had there."""
    lines = prog.split("\n")
    i = next(k for k, l in enumerate(lines) if l.startswith(f"def {task['name']}("))
    j = i + 1
    while j < len(lines) and re.match(r"^\s+(requires|ensures)\b", lines[j]):
        j += 1
    head = ["    " + c for c in task["contracts"]] + ["    ensures " + c for c in clauses]
    return "\n".join(lines[: i + 1] + head + lines[j:])


def fence(code: str) -> str:
    return "```veri\n" + code + "\n```"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--body_adapter", default="runs/grpo/final")
    ap.add_argument("--n_bodies", type=int, default=8)
    ap.add_argument("--n_contracts", type=int, default=16)
    ap.add_argument("--min_score", type=float, default=0.5)
    ap.add_argument("--out", default="data/warmup_v1.json")
    args = ap.parse_args()
    torch.cuda.set_per_process_memory_fraction(0.75)  # same guard rail as every GPU job here
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(MODEL, padding_side="left")
    base = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16, device_map="cuda")
    model = PeftModel.from_pretrained(base, args.body_adapter)
    model.eval()
    torch.manual_seed(0)
    bank = harness.load_wrong_outputs()
    tasks = [t for t in harness.load_tasks()["train"] if bank.get(t["name"])]

    # 1. bodies from the run 1 adapter
    outs = generate(model, tok, [harness.prompt_veri(t) for t in tasks], args.n_bodies, 0.8, 512)
    bodies = {}
    for t, texts in zip(tasks, outs):
        for txt in texts:
            if harness.grade_veri(txt, t)["passed"]:
                bodies[t["name"]] = harness.extract_code(txt, t["name"])
                break
    with_body = [t for t in tasks if t["name"] in bodies]
    print(f"bodies: {len(with_body)}/{len(tasks)} tasks, {time.time() - t0:.0f}s", flush=True)

    # 2. contract candidates from the base model
    prompts = [[{"role": "system", "content": harness.SYSTEM_VERI},
                {"role": "user", "content": ASK.format(prog=bodies[t["name"]])}] for t in with_body]
    with model.disable_adapter():
        outs = generate(model, tok, prompts, args.n_contracts, 1.0, 200)
    print(f"contract samples done, {time.time() - t0:.0f}s", flush=True)

    # 3. filter
    rows, stats = [], []
    for t, texts in zip(with_body, outs):
        spec = set(c[len("ensures "):] for c in t["contracts"] if c.startswith("ensures "))
        cands = []
        for txt in texts:
            for c in ENSURES.findall(txt):
                if c not in cands and c not in spec and harness.RESULT_RE.search(c):
                    cands.append(c)
        scored = []
        for c in cands:
            g = harness.grade_contracts(fence(with_clauses(bodies[t["name"]], t, [c])), t)
            if g["valid"] and g["sound"] and g["score_v3"] > 0:
                scored.append((g["score_v3"], c))
        scored.sort(key=lambda x: (-x[0], len(x[1])))
        best, kept = (scored[0][0], [scored[0][1]]) if scored else (0.0, [])
        for s, c in scored[1:]:
            g = harness.grade_contracts(fence(with_clauses(bodies[t["name"]], t, kept + [c])), t)
            if g["sound"] and g["score_v3"] > best + 1e-9:
                best, kept = g["score_v3"], kept + [c]
                break
        stats.append({"task": t["name"], "candidates": len(cands), "sound_and_useful": len(scored),
                      "score_v3": round(best, 3), "kept": kept})
        if kept and best >= args.min_score:
            code = with_clauses(bodies[t["name"]], t, kept)
            assert harness.grade_veri(fence(code), t)["passed"]
            rows.append({"task": t["name"], "completion": fence(code), "score_v3": round(best, 3)})
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as fh:
        json.dump({"rows": rows, "stats": stats, "args": vars(args)}, fh, indent=1)
    n_train = len(harness.load_tasks()["train"])
    print(f"warm-up set: {len(rows)} tasks kept (of {n_train} training tasks, {len(tasks)} with a non-empty "
          f"bank, {len(with_body)} with a passing body); mean score_v3 of kept "
          f"{sum(r['score_v3'] for r in rows) / max(1, len(rows)):.2f}; {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
