"""Phase B of v2: one revision round with different feedback (inference only).

The initial programs are run 1's saved generations on the v1 test set (results/v1_rl_veri_test_samples.jsonl:
1 greedy + 8 sampled per task). Each one is sent back to the same model (run 1 adapter, prompt v1) with:
  a  no information ("check your function");
  b  execution feedback on the examples shown in the task prompt (not the hidden tests);
  c  the compiler's static summary of the function, its possible run-time errors, and the spec check
     (PROVED / REFUTED with the confirmed counter-example / UNKNOWN), from results/static/v2_test.jsonl;
  d  b and c together.
Programs that do not compile get their compiler errors in b, c and d. The revision is graded like any program.
Greedy initial programs are revised greedily, sampled ones with sampling (T = 0.8).

    python phase_b.py --arms a,b,c,d
Output: results/v2_init_veri_test_samples.jsonl (a copy of the initial programs, for stats.py) and
results/v2_rev_<arm>_veri_test_samples.jsonl, plus the exact feedback texts in results/v2_feedback.jsonl.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import time

os.environ.setdefault("USE_HUB_KERNELS", "NO")

import harness
import veri
import veri_summary as vs
from static_eval import build

INSTRUCTION = ("Reply with the complete corrected function in a single ```veri code block. "
               "If you think it is already correct, repeat it unchanged.")


def compile_feedback(grade):
    errs = grade.get("errors") or [{"kind": "parse_error", "line": 0, "message": "no code block found"}]
    return "Your code does not compile. Compiler errors:\n" + "\n".join(json.dumps(e) for e in errs[:3])


def exec_feedback(text, task):
    full, _, _, err = build(text, task)
    if err:
        return None
    lines = []
    for t in task["tests"][: task["n_examples"]]:
        args = ", ".join(veri.show(a) for a in t["args"])
        call = f"{task['name']}({args})"
        try:
            out = veri.call(full, task["name"], veri.copyv(t["args"]), fuel=100_000)
            ok = harness.same_value(out, t["expected"])
            lines.append(f"- {call} returned {veri.show(out)}, expected {veri.show(t['expected'])}"
                         + (" (ok)" if ok else " (WRONG)"))
        except veri.VeriError as e:
            lines.append(f"- {call} raised an error: {json.dumps(e.to_dict())}")
        except RecursionError:
            lines.append(f"- {call} raised an error: recursion too deep")
    head = "I ran your function on the examples from the task:\n"
    tail = "\nAll examples pass." if all(l.endswith("(ok)") for l in lines) else ""
    return head + "\n".join(lines) + tail


def static_feedback(row, task):
    if row is None or row.get("status") != "ok":
        reason = (row or {}).get("reason") or (row or {}).get("status", "not analysed")
        return f"The Veri compiler could not analyse this function ({reason})."
    msg = ("The Veri compiler computed a summary of what your function can return. It is sound: every possible "
           "run of the function body lies inside it.\n```\n" + row["text"] + "\n```\n")
    spec = row.get("spec", {})
    v = spec.get("verdict")
    if v == "PROVED":
        msg += ("The compiler proved that every value the function returns satisfies its `ensures` contracts and "
                "that no run-time error is possible.")
    elif v == "REFUTED":
        ce = spec["counterexample"]
        args = ", ".join(veri.show(a) for a in ce["args"])
        o = ce["outcome"]
        msg += (f"The compiler found an input that breaks the specification: {task['name']}({args}) fails with "
                f"{o.get('kind')}: {o.get('message', '')}")
    elif v == "NO_ENSURES":
        msg += "The task has no `ensures` contract to check."
    else:
        msg += "The compiler could neither prove nor refute the `ensures` contracts."
    return msg + "\nCompare this summary with what the function is supposed to return."


def feedback(arm, rec, task, row):
    g = rec["grade"]
    if arm == "a":
        return "Check your function carefully against the task. If anything is wrong, fix it."
    if not g.get("check"):
        return compile_feedback(g)
    parts = []
    if arm in ("b", "d"):
        parts.append(exec_feedback(rec["text"], task) or compile_feedback(g))
    if arm in ("c", "d"):
        parts.append(static_feedback(row, task))
    return "\n\n".join(parts)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", default="a,b,c,d")
    ap.add_argument("--init_tag", default="v1_rl_veri_test")
    ap.add_argument("--static", default="results/static/v2_test.jsonl")
    ap.add_argument("--adapter", default="runs/grpo/final")
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--max_new_tokens", type=int, default=512)
    ap.add_argument("--prefix", default="v2", help="output names: results/<prefix>_rev_<arm>_veri_test_samples.jsonl")
    ap.add_argument("--dry", action="store_true", help="write the feedback texts only, no generation")
    args = ap.parse_args()

    tasks = {t["name"]: t for t in harness.load_tasks()["test"]}
    init = [json.loads(l) for l in open(f"results/{args.init_tag}_samples.jsonl")]
    shutil.copy(f"results/{args.init_tag}_samples.jsonl", f"results/{args.prefix}_init_veri_test_samples.jsonl")
    static = {}
    for l in open(args.static):
        r = json.loads(l)
        if r.get("tag") == args.init_tag:
            static[r["i"]] = r
    arms = args.arms.split(",")
    fb = {arm: [feedback(arm, rec, tasks[rec["task"]], static.get(i)) for i, rec in enumerate(init)] for arm in arms}
    with open(f"results/{args.prefix}_feedback.jsonl", "w") as fh:
        for i, rec in enumerate(init):
            fh.write(json.dumps({"i": i, "task": rec["task"], "mode": rec["mode"],
                                 **{arm: fb[arm][i] for arm in arms}}) + "\n")
    if args.dry:
        print("feedback written")
        return

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from evaluate import MODEL, generate
    torch.cuda.set_per_process_memory_fraction(0.75)  # same guard rail as evaluate.py / train_grpo.py
    tok = AutoTokenizer.from_pretrained(MODEL, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16, device_map="cuda")
    if args.adapter != "none":
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, args.adapter).merge_and_unload()
    model.eval()
    for arm in arms:
        torch.manual_seed(0)
        t0 = time.time()
        convs = [harness.prompt_veri(tasks[rec["task"]]) + [
            {"role": "assistant", "content": rec["text"]},
            {"role": "user", "content": fb[arm][i] + "\n\n" + INSTRUCTION}] for i, rec in enumerate(init)]
        out = [None] * len(init)
        for mode, temp in (("greedy", 0.0), ("sampled", args.temperature)):
            idx = [i for i, r in enumerate(init) if r["mode"] == mode]
            gens = generate(model, tok, [convs[i] for i in idx], 1, temp, args.max_new_tokens)
            for i, g in zip(idx, gens):
                out[i] = g[0]
        with open(f"results/{args.prefix}_rev_{arm}_veri_test_samples.jsonl", "w") as fh:
            for rec, txt in zip(init, out):
                t = tasks[rec["task"]]
                fh.write(json.dumps({"task": rec["task"], "mode": rec["mode"], "text": txt,
                                     "grade": harness.grade_veri(txt, t),
                                     "initial_passed": rec["grade"]["passed"]}) + "\n")
        n = len(init)
        acc = sum(json.loads(l)["grade"]["passed"] for l in open(f"results/{args.prefix}_rev_{arm}_veri_test_samples.jsonl")) / n
        print(json.dumps({"arm": arm, "seconds": round(time.time() - t0, 1), "pass_rate_all_programs": round(acc, 3)}),
              flush=True)


if __name__ == "__main__":
    main()
