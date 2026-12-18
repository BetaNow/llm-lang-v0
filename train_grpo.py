"""Short GRPO + LoRA training on the Veri training tasks.

Graded reward (harness.grade_veri):
  0.1 if the code parses, +0.2 if it passes the static checker, +0.7 * fraction of tests passed.

python train_grpo.py --max_steps 200 --time_limit_min 100
"""
from __future__ import annotations

import argparse
import json
import os
import random
import time

# no C compiler on the machine: disable the Triton kernels downloaded from the Hub
os.environ.setdefault("USE_HUB_KERNELS", "NO")
# fewer fragmented blocks -> lower reserved memory
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch
from datasets import Dataset
from peft import LoraConfig
from transformers import TrainerCallback
import trl.kernels.chunked_logprob as _chunked_logprob
from trl import GRPOConfig, GRPOTrainer

# Same reason: TRL's chunked log-prob kernel is JIT-compiled by Triton, which needs a C compiler.
# Use its pure-PyTorch fallback (same math, slower).
_chunked_logprob._TRITON_AVAILABLE = False

import harness

MODEL = "Qwen/Qwen2.5-Coder-1.5B-Instruct"


class StatsCallback(TrainerCallback):
    """Time per step, peak VRAM (torch) and stop after a time budget."""

    def __init__(self, path, time_limit_s):
        self.path, self.time_limit_s = path, time_limit_s
        self.t_start = self.t_last = None

    def on_train_begin(self, args, state, control, **kw):
        self.t_start = self.t_last = time.time()
        torch.cuda.reset_peak_memory_stats()

    def on_step_end(self, args, state, control, **kw):
        now = time.time()
        rec = {"step": state.global_step, "step_s": round(now - self.t_last, 2), "elapsed_s": round(now - self.t_start, 1),
               "max_alloc_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2),
               "max_reserved_gb": round(torch.cuda.max_memory_reserved() / 2**30, 2)}
        self.t_last = now
        with open(self.path, "a") as fh:
            fh.write(json.dumps(rec) + "\n")
        if now - self.t_start > self.time_limit_s:
            print(f"time budget reached at step {state.global_step}, stopping", flush=True)
            control.should_training_stop = True
            control.should_save = True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max_steps", type=int, default=200)
    ap.add_argument("--time_limit_min", type=float, default=100)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--num_generations", type=int, default=8)
    ap.add_argument("--prompts_per_step", type=int, default=4)
    ap.add_argument("--micro_batch", type=int, default=4)
    ap.add_argument("--max_completion_length", type=int, default=320)
    ap.add_argument("--vram_fraction", type=float, default=0.75,
                    help="hard cap on PyTorch GPU memory (fraction of the card)")
    ap.add_argument("--out", default="runs/grpo")
    ap.add_argument("--reward", choices=["v1", "v2", "v3", "v4", "v5"], default="v1",
                    help="v1: 0.1 parse + 0.2 check + 0.7 tests. "
                         "v2: 0.1 parse + 0.1 check + 0.6 tests + 0.2 contract quality (mutation testing). "
                         "v3: same weights, contract quality = share of silent wrong outputs rejected by own "
                         "result clauses (harness.grade_contracts score_v3). "
                         "v4: same weights as v3, but no double penalty: tests run with the specification's "
                         "contracts only, and an unsound own contract costs the contract weight once (-0.2). "
                         "v5: v1 + 0.1 when the static analyser PROVES the task's ensures (veri_summary.py)")
    ap.add_argument("--beta", type=float, default=0.0,
                    help="KL coefficient. With --init_adapter, TRL copies the starting adapter as a frozen 'ref' "
                         "adapter, so the KL term pulls toward the warm-up model, not the base model")
    ap.add_argument("--init_adapter", default=None,
                    help="start from an existing LoRA adapter (e.g. runs/grpo/final) instead of a fresh one")
    ap.add_argument("--ask_contracts", nargs="?", const="v2", default=None, choices=["v2", "v3"],
                    help="ask for own ensures clauses: v2 = request only, v3 = request + examples (bare flag = v2)")
    args = ap.parse_args()

    # Safety: on 2026-12-13 a run that let PyTorch reserve 16.7 GB on this 16 GB card (WSL2 then spills into
    # shared system memory) ended in a Windows crash (bugcheck 0x133). With a hard cap, running out of memory
    # raises a CUDA OOM error in this process instead.
    torch.cuda.set_per_process_memory_fraction(args.vram_fraction)

    os.makedirs(args.out, exist_ok=True)
    tasks = harness.load_tasks()["train"]
    by_name = {t["name"]: t for t in tasks}
    rows = [{"prompt": harness.prompt_veri(t, args.ask_contracts), "task_name": t["name"]} for t in tasks]
    W = {"v1": dict(parse=0.1, check=0.2, tests=0.7, contracts=0.0),
         "v2": dict(parse=0.1, check=0.1, tests=0.6, contracts=0.2),
         "v3": dict(parse=0.1, check=0.1, tests=0.6, contracts=0.2),
         "v4": dict(parse=0.1, check=0.1, tests=0.6, contracts=0.2),
         "v5": dict(parse=0.1, check=0.2, tests=0.7, contracts=0.0, proved=0.1)}[args.reward]
    W.setdefault("proved", 0.0)
    SCORE = "score_v3" if args.reward in ("v3", "v4") else "score"
    V4 = args.reward == "v4"
    random.Random(0).shuffle(rows)
    ds = Dataset.from_list(rows)

    cache: dict = {}

    def contract_term(g):
        """Contract score in [0, 1] (v2/v3), or in [-1, 1] for v4 (-1 when the own clauses are unsound)."""
        c = g.get("contracts")
        if not c or not g["check"]:
            return 0.0
        if V4 and c["n_own"] and c["sound"] is False:
            return -1.0
        return c[SCORE]
    reward_log = open(os.path.join(args.out, "rewards.jsonl"), "a")

    def graded(completions, task_name):
        out, todo = [], []
        for c, name in zip(completions, task_name):
            text = c[0]["content"] if isinstance(c, list) else c
            key = (name, text)
            if key not in cache:
                g = harness.grade_veri(text, by_name[name], own_contracts=not V4)
                g["contracts"] = harness.grade_contracts(text, by_name[name]) if W["contracts"] else None
                g["cterm"] = contract_term(g)
                g["verdict"] = None
                if W["proved"] and g["check"]:
                    todo.append((key, text, by_name[name]))
                cache[key] = g
            out.append(cache[key])
        if todo:  # static spec check, one process per program (libz3 can segfault), in parallel
            import static_eval
            for (key, _, _), v in zip(todo, static_eval.verdicts_isolated([(t, task) for _, t, task in todo])):
                cache[key]["verdict"] = v["verdict"]
        for g in out:
            g["proved"] = 1.0 if g.get("verdict") == "PROVED" else 0.0
        return out

    # three functions whose sum is the graded reward; TRL logs each one separately
    def r_parse(prompts, completions, task_name, trainer_state=None, log_metric=None, **kw):
        gs = graded(completions, task_name)
        if log_metric is not None:
            log_metric("frac_full_pass", sum(g["passed"] for g in gs) / len(gs))
            if W["contracts"]:
                cs = [g["contracts"] for g in gs if g["check"]]
                if cs:
                    log_metric("own_contracts_per_program", sum(c["n_own"] for c in cs) / len(cs))
                    log_metric("contract_unsound_share", sum(c["sound"] is False for c in cs) / len(cs))
                    log_metric("result_clause_share", sum(c["n_result"] > 0 for c in cs) / len(cs))
                    log_metric("wrong_output_rejection", sum(c["score_v3"] for c in cs) / len(cs))
                    with_m = [c for c in cs if c["n_mutants"]]
                    if with_m:
                        log_metric("mutant_kill_rate", sum(c["kills"] for c in with_m) / sum(c["n_mutants"] for c in with_m))
            if W["proved"]:
                comp = [g for g in gs if g["check"]]
                log_metric("proved_share", sum(g["proved"] for g in comp) / max(1, len(comp)))
                ok = [g for g in comp if g["passed"]]
                bad = [g for g in comp if not g["passed"]]
                if ok:
                    log_metric("proved_share_passing", sum(g["proved"] for g in ok) / len(ok))
                if bad:
                    log_metric("proved_share_failing", sum(g["proved"] for g in bad) / len(bad))
        if trainer_state is not None:
            reward_log.write(json.dumps({"step": trainer_state.global_step,
                                         "rewards": [round(W["parse"] * g["parse"] + W["check"] * g["check"] + W["tests"] * g["frac"]
                                                           + W["contracts"] * g["cterm"] + W["proved"] * g["proved"], 3)
                                                     for g in gs],
                                         "verdicts": [g.get("verdict") for g in gs],
                                         "contract_scores": [g["cterm"] if g["contracts"] else None for g in gs],
                                         "parse": [g["parse"] for g in gs], "check": [g["check"] for g in gs],
                                         "passed": [g["passed"] for g in gs], "tasks": list(task_name)}) + "\n")
            reward_log.flush()
        return [W["parse"] * g["parse"] for g in gs]

    def r_check(prompts, completions, task_name, **kw):
        return [W["check"] * g["check"] for g in graded(completions, task_name)]

    def r_tests(prompts, completions, task_name, **kw):
        out = [W["tests"] * g["frac"] for g in graded(completions, task_name)]
        if len(cache) > 20000:
            cache.clear()
        return out

    def r_proved(prompts, completions, task_name, **kw):
        return [W["proved"] * g["proved"] for g in graded(completions, task_name)]

    def r_contracts(prompts, completions, task_name, **kw):
        # only programs that pass the static checker can earn it
        return [W["contracts"] * g["cterm"] for g in graded(completions, task_name)]

    total = args.num_generations * args.prompts_per_step
    accum = total // args.micro_batch
    cfg = GRPOConfig(
        output_dir=args.out,
        learning_rate=args.lr,
        lr_scheduler_type="constant_with_warmup",
        warmup_steps=5,
        max_steps=args.max_steps,
        per_device_train_batch_size=args.micro_batch,
        gradient_accumulation_steps=accum,
        num_generations=args.num_generations,
        max_completion_length=args.max_completion_length,
        temperature=0.9,
        beta=args.beta,
        bf16=True,
        gradient_checkpointing=True,
        logging_steps=1,
        save_steps=20,
        save_total_limit=3,
        report_to="none",
        seed=0,
        model_init_kwargs={"dtype": torch.bfloat16},
    )
    lora = LoraConfig(r=32, lora_alpha=64, lora_dropout=0.05, task_type="CAUSAL_LM",
                      target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
    model, peft_cfg = MODEL, lora
    if args.init_adapter:  # continue training an existing adapter (curriculum: language first, then contracts)
        from peft import PeftModel
        from transformers import AutoModelForCausalLM
        base = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16)
        model, peft_cfg = PeftModel.from_pretrained(base, args.init_adapter, is_trainable=True), None
    funcs = [r_parse, r_check, r_tests] + ([r_contracts] if W["contracts"] else []) + ([r_proved] if W["proved"] else [])
    trainer = GRPOTrainer(model=model, reward_funcs=funcs, args=cfg, train_dataset=ds,
                          peft_config=peft_cfg, callbacks=[StatsCallback(os.path.join(args.out, "steps.jsonl"), args.time_limit_min * 60)])
    t0 = time.time()
    trainer.train()
    trainer.save_model(os.path.join(args.out, "final"))
    with open(os.path.join(args.out, "log_history.json"), "w") as fh:
        json.dump(trainer.state.log_history, fh, indent=1)
    print(f"finished in {(time.time() - t0) / 60:.1f} min, {trainer.state.global_step} steps", flush=True)


if __name__ == "__main__":
    main()
