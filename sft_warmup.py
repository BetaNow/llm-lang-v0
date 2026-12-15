"""Supervised warm-up before GRPO run 3: teach the model to write precise postconditions.

Data: HALF of the training tasks (every other one, so each category is represented), prompt v3, and as target
the Veri reference solution with the hand-written postconditions of sft_contracts.py. The other half of the
training tasks is never seen here, so GRPO still has tasks where it must find contracts by itself.
Test tasks are not used.

python sft_warmup.py --out runs/sft_warmup   (a few minutes on the RTX 5080)

Run 4: --data data/warmup_v1.json uses instead the model-generated, machine-filtered contracts of
gen_warmup.py, on every training task where a good one was found (no hand-written data).
"""
from __future__ import annotations

import argparse
import json
import os
import time

os.environ.setdefault("USE_HUB_KERNELS", "NO")  # no C compiler: no Triton kernels from the Hub
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch
from datasets import Dataset
from peft import LoraConfig
import trl.kernels.chunked_logprob as _chunked_logprob
from trl import SFTConfig, SFTTrainer

# no C compiler: use the pure-PyTorch fallback of TRL's chunked log-prob kernel (same as train_grpo.py)
_chunked_logprob._TRITON_AVAILABLE = False

import harness
import sft_contracts

MODEL = "Qwen/Qwen2.5-Coder-1.5B-Instruct"


def sft_tasks(train):
    return train[::2]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="runs/sft_warmup")
    ap.add_argument("--epochs", type=float, default=2)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--data", default=None, help="warm-up set from gen_warmup.py (default: hand-written, run 3)")
    args = ap.parse_args()
    torch.cuda.set_per_process_memory_fraction(0.75)  # same guard rail as the GRPO runs

    train = harness.load_tasks()["train"]
    if args.data:
        by = {t["name"]: t for t in train}
        gen = json.load(open(args.data))["rows"]
        tasks = [by[r["task"]] for r in gen]
        targets = [r["completion"] for r in gen]
    else:
        tasks = sft_tasks(train)
        targets = ["```veri\n" + sft_contracts.with_contracts(t) + "\n```" for t in tasks]
    rows = [{"prompt": harness.prompt_veri(t, "v3"), "completion": [{"role": "assistant", "content": c}]}
            for t, c in zip(tasks, targets)]
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "sft_tasks.json"), "w") as fh:
        json.dump([t["name"] for t in tasks], fh)

    cfg = SFTConfig(output_dir=args.out, num_train_epochs=args.epochs, learning_rate=args.lr,
                    lr_scheduler_type="constant_with_warmup", warmup_steps=2,
                    per_device_train_batch_size=2, gradient_accumulation_steps=2,
                    max_length=2048, completion_only_loss=True, bf16=True, gradient_checkpointing=True,
                    logging_steps=1, save_strategy="no", report_to="none", seed=0,
                    model_init_kwargs={"dtype": torch.bfloat16})
    lora = LoraConfig(r=32, lora_alpha=64, lora_dropout=0.05, task_type="CAUSAL_LM",
                      target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
    trainer = SFTTrainer(model=MODEL, args=cfg, train_dataset=Dataset.from_list(rows), peft_config=lora)
    t0 = time.time()
    trainer.train()
    trainer.save_model(os.path.join(args.out, "final"))
    with open(os.path.join(args.out, "log_history.json"), "w") as fh:
        json.dump(trainer.state.log_history, fh, indent=1)
    print(f"SFT finished in {(time.time() - t0) / 60:.1f} min, {trainer.state.global_step} steps, "
          f"{len(tasks)} tasks, peak reserved {torch.cuda.max_memory_reserved() / 2**30:.2f} GB", flush=True)


if __name__ == "__main__":
    main()
