"""Measure pass@1 (greedy + sampled) in Veri and/or Python.

python evaluate.py --langs veri,py --split test --tag base
python evaluate.py --langs veri --split test --adapter runs/grpo/final --tag rl
"""
from __future__ import annotations

import argparse
import json
import os
import time
from collections import Counter

# no C compiler on the machine: disable the Triton kernels downloaded from the Hub
os.environ.setdefault("USE_HUB_KERNELS", "NO")

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

import harness

MODEL = "Qwen/Qwen2.5-Coder-1.5B-Instruct"


def generate(model, tok, prompts, n, temperature, max_new_tokens, batch_seqs=32):
    """Return a list (one per prompt) of n texts."""
    texts = [tok.apply_chat_template(p, tokenize=False, add_generation_prompt=True) for p in prompts]
    per_batch = max(1, batch_seqs // n)
    out = []
    for i in range(0, len(texts), per_batch):
        chunk = texts[i:i + per_batch]
        enc = tok(chunk, return_tensors="pt", padding=True).to(model.device)
        kw = dict(max_new_tokens=max_new_tokens, pad_token_id=tok.pad_token_id)
        if n == 1 and temperature == 0:
            kw.update(do_sample=False)
        else:
            kw.update(do_sample=True, temperature=temperature, top_p=1.0, top_k=0, num_return_sequences=n)
        with torch.no_grad():
            gen = model.generate(**enc, **kw)
        gen = gen[:, enc["input_ids"].shape[1]:]
        dec = tok.batch_decode(gen, skip_special_tokens=True)
        for j in range(len(chunk)):
            out.append(dec[j * n:(j + 1) * n])
    return out


def summarize(records, lang):
    tasks = sorted({r["task"] for r in records})
    s = {}
    for mode in ("greedy", "sampled"):
        rs = [r for r in records if r["mode"] == mode]
        if not rs:
            continue
        per_task = {t: [r["grade"]["passed"] for r in rs if r["task"] == t] for t in tasks}
        s[mode] = {
            "pass@1": sum(sum(v) / len(v) for v in per_task.values()) / len(tasks),
            "tasks_solved_any": sum(any(v) for v in per_task.values()),
            "n_samples": len(rs),
            "parse_rate": sum(r["grade"]["parse"] for r in rs) / len(rs),
            "mean_test_frac": sum(r["grade"]["frac"] for r in rs) / len(rs),
            "outcomes": dict(Counter(o for r in rs for o in r["grade"]["outcomes"])),
        }
        if lang == "veri":
            s[mode]["check_rate"] = sum(r["grade"]["check"] for r in rs) / len(rs)
            s[mode]["first_error_kinds"] = dict(Counter(r["grade"]["errors"][0]["kind"] for r in rs if r["grade"]["errors"]))
            s[mode]["mean_reward"] = sum(r["grade"]["reward"] for r in rs) / len(rs)
            cs = [r["contracts"] for r in rs if r.get("contracts", {}).get("valid")]
            own = [c for c in cs if c["n_own"]]
            withm = [c for c in cs if c["n_mutants"]]
            s[mode]["contracts"] = {
                "own_contracts_per_program": sum(c["n_own"] for c in cs) / max(1, len(cs)),
                "share_with_own_contracts": len(own) / max(1, len(cs)),
                "sound_share_of_those": sum(bool(c["sound"]) for c in own) / max(1, len(own)),
                "mutant_kill_rate": sum(c["kills"] for c in withm) / max(1, sum(c["n_mutants"] for c in withm)),
                "share_with_result_clause": sum(c.get("n_result", 0) > 0 for c in cs) / max(1, len(cs)),
                "wrong_output_rejection": sum(c.get("score_v3", 0) for c in cs) / max(1, len(cs)),
            }
    s["n_tasks"] = len(tasks)
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--langs", default="veri,py")
    ap.add_argument("--split", default="test")
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--ask_contracts", nargs="?", const="v2", default=None, choices=["v2", "v3"],
                    help="ask for own ensures clauses: v2 = request only, v3 = request + examples (bare flag = v2)")
    ap.add_argument("--n_samples", type=int, default=8)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--max_new_tokens", type=int, default=512)
    args = ap.parse_args()

    # same guard rail as train_grpo.py: never let PyTorch over-subscribe the 16 GB card (WSL2 crash risk)
    torch.cuda.set_per_process_memory_fraction(0.75)
    tok = AutoTokenizer.from_pretrained(MODEL, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16, device_map="cuda")
    if args.adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, args.adapter).merge_and_unload()
    model.eval()
    tasks = harness.load_tasks()[args.split]
    os.makedirs("results", exist_ok=True)
    torch.manual_seed(0)

    for lang in args.langs.split(","):
        t0 = time.time()
        mk = (lambda t: harness.prompt_veri(t, args.ask_contracts)) if lang == "veri" else harness.prompt_py
        grade = harness.grade_veri if lang == "veri" else harness.grade_py
        prompts = [mk(t) for t in tasks]
        records = []
        for mode, n, temp in (("greedy", 1, 0.0), ("sampled", args.n_samples, args.temperature)):
            outs = generate(model, tok, prompts, n, temp, args.max_new_tokens)
            for t, texts in zip(tasks, outs):
                for txt in texts:
                    rec = {"task": t["name"], "mode": mode, "text": txt, "grade": grade(txt, t)}
                    if lang == "veri":
                        rec["contracts"] = harness.grade_contracts(txt, t)
                    records.append(rec)
        summ = summarize(records, lang)
        summ.update(lang=lang, split=args.split, tag=args.tag, adapter=args.adapter, seconds=round(time.time() - t0, 1))
        name = f"results/{args.tag}_{lang}_{args.split}"
        with open(name + ".json", "w") as fh:
            json.dump(summ, fh, indent=1)
        with open(name + "_samples.jsonl", "w") as fh:
            for r in records:
                fh.write(json.dumps(r) + "\n")
        print(json.dumps({k: summ[k] for k in ("tag", "lang", "split", "seconds")}),
              "greedy pass@1=%.3f sampled pass@1=%.3f" % (summ["greedy"]["pass@1"], summ["sampled"]["pass@1"]), flush=True)


if __name__ == "__main__":
    main()
