"""v3 step 2: compiler-constrained decoding (inference only).

    python constrained.py --model base --levels none,syntax,scope,types
    python constrained.py --model rl1 --adapter runs/grpo/final --levels none,syntax,scope,types

The model never emits a token that makes its Veri code impossible to complete (veri_prefix.py decides). Design:
the answer is prefilled with "```veri\\n" so that every generated token is code until the closing fence. At each
step, for each sequence, the processor draws a token from the model's distribution exactly as unconstrained
sampling would (temperature T over the logits after Qwen's repetition penalty; argmax for greedy), asks the
prefix checker whether code + token is still viable, and if not removes that token and draws again (greedy:
takes the next best). Only the drawn candidates are checked, never the whole vocabulary. The closing fence and
the end-of-sequence token are allowed only when the code is a finished, valid program at that level. A sequence
stops right after its closing fence. If no candidate is accepted (dead end), the sequence stops there.
Level "none" runs the same loop with every candidate accepted: the unconstrained reference with the same prefill.

Outputs: results/v3cd_<model>_<level>_veri_test_samples.jsonl (same records as evaluate.py, plus a "cd" field
with per-program decoding statistics) and results/v3cd_<model>_<level>_veri_test.json (summary).
"""
from __future__ import annotations

import argparse
import json
import os
import time
from collections import Counter

os.environ.setdefault("USE_HUB_KERNELS", "NO")

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, LogitsProcessor, LogitsProcessorList

import harness
import veri_prefix as vp

MODEL = "Qwen/Qwen2.5-Coder-1.5B-Instruct"
PREFILL = "```veri\n"
FENCE = "```"
MAX_DRAWS = 64       # sampled: rejected draws before scanning the top candidates in order
SCAN = 2048          # candidates scanned (by probability) before declaring a dead end


class Row:
    def __init__(self, task):
        self.task = task
        self.code = ""
        self.fence = None     # text after the first backtick, once the closing fence has started
        self.done = False
        self.steps = 0        # tokens chosen
        self.off_top = 0      # steps where the model's own first choice was rejected
        self.rejected = 0     # rejected candidates in total
        self.ended = "max_tokens"
        self.check_s = 0.0
        self._complete = {}

    def stats(self):
        return {"tokens": self.steps, "off_top_steps": self.off_top, "rejected": self.rejected,
                "ended": self.ended, "check_s": round(self.check_s, 4)}


class VeriConstraint(LogitsProcessor):
    def __init__(self, rows, level, strs, eos_ids, temperature, greedy):
        self.rows, self.level, self.strs, self.eos_ids = rows, level, strs, set(eos_ids)
        self.eos = eos_ids[0]
        self.T, self.greedy = temperature, greedy

    # --- acceptance -------------------------------------------------------
    def _complete(self, row, code):
        if code not in row._complete:
            row._complete[code] = vp.complete_ok(code, self.level, row.task)
        return row._complete[code]

    def accept(self, row, c):
        """(ok, new_code, new_fence) for candidate token c."""
        if c in self.eos_ids:
            ok = self.level == "none" or row.fence is not None or self._complete(row, row.code)
            return ok, row.code, row.fence
        s = self.strs[c]
        if s is None or s == "":
            return self.level == "none", row.code, row.fence
        if row.fence is not None:
            f = row.fence + s
            ok = self.level == "none" or f.startswith(FENCE) or FENCE.startswith(f)
            return ok, row.code, f
        full = row.code + s
        if "`" in full:
            k = full.index("`")
            code, f = full[:k], full[k:]
            if self.level == "none":
                return True, code, f
            ok = (f.startswith(FENCE) or FENCE.startswith(f)) and self._complete(row, code)
            return ok, code, f
        if self.level == "none":
            return True, full, None
        return vp.viable(full, self.level), full, None

    # --- candidate order ----------------------------------------------------
    def candidates(self, logits):
        if self.greedy:
            top = torch.topk(logits, SCAN).indices.tolist()
            yield from top
            return
        probs = torch.softmax(logits.float() / self.T, dim=-1)
        tried = set()
        for _ in range(MAX_DRAWS):
            c = int(torch.multinomial(probs, 1))
            yield c
            tried.add(c)
            probs[c] = 0.0
            if float(probs.sum()) <= 0:
                return
        for c in torch.topk(probs, SCAN).indices.tolist():
            if c not in tried:
                yield c

    def choose(self, row, logits):
        t0 = time.perf_counter()
        first = True
        for c in self.candidates(logits):
            ok, code, fence = self.accept(row, c)
            if ok:
                row.code, row.fence = code, fence
                if c in self.eos_ids:
                    row.done, row.ended = True, "eos"
                elif fence is not None and fence.startswith(FENCE):
                    row.done, row.ended = True, "fence"
                row.steps += 1
                row.check_s += time.perf_counter() - t0
                return c
            row.rejected += 1
            if first:
                row.off_top += 1
            first = False
        row.done, row.ended = True, "dead_end"
        row.check_s += time.perf_counter() - t0
        return self.eos

    def __call__(self, input_ids, scores):
        out = torch.full_like(scores, float("-inf"))
        for b, row in enumerate(self.rows):
            if row.done:
                out[b, self.eos] = 0.0
                continue
            out[b, self.choose(row, scores[b])] = 0.0
        return out


def vocab_strings(tok, size):
    strs = [None] * size
    for i in range(min(size, len(tok))):
        strs[i] = tok.decode([i], skip_special_tokens=False, clean_up_tokenization_spaces=False)
    for i in tok.all_special_ids:
        if i < size:
            strs[i] = None  # special tokens are never code (end-of-sequence ids are handled apart)
    return strs


def run_level(model, tok, tasks, level, strs, eos_ids, n, temperature, max_new_tokens, batch_seqs=32):
    records = []
    times = {}
    for mode, k, greedy in (("greedy", 1, True), ("sampled", n, False)):
        per_batch = max(1, batch_seqs // k)
        t_mode = time.time()
        for i in range(0, len(tasks), per_batch):
            chunk = tasks[i:i + per_batch]
            texts = [tok.apply_chat_template(harness.prompt_veri(t), tokenize=False, add_generation_prompt=True)
                     + PREFILL for t in chunk]
            enc = tok(texts, return_tensors="pt", padding=True).to(model.device)
            rows = [Row(t) for t in chunk for _ in range(k)]
            proc = VeriConstraint(rows, level, strs, eos_ids, temperature, greedy)
            kw = dict(max_new_tokens=max_new_tokens, pad_token_id=tok.pad_token_id,
                      logits_processor=LogitsProcessorList([proc]))
            if greedy:
                kw.update(do_sample=False)
            else:
                kw.update(do_sample=True, temperature=temperature, top_p=1.0, top_k=0, num_return_sequences=k)
            with torch.no_grad():
                gen = model.generate(**enc, **kw)
            gen = gen[:, enc["input_ids"].shape[1]:]
            dec = tok.batch_decode(gen, skip_special_tokens=True)
            for row, d in zip(rows, dec):
                text = PREFILL + d
                rec = {"task": row.task["name"], "mode": mode, "level": level, "text": text,
                       "grade": harness.grade_veri(text, row.task), "cd": row.stats()}
                records.append(rec)
        times[mode] = round(time.time() - t_mode, 1)
    return records, times


def run_level_bt(model, tok, tasks, level, strs, eos_ids, n, temperature, max_new_tokens, budget, batch_seqs=32):
    """Same as run_level, with the hand-written decoding loop of backtrack.py (backtracking budget per row)."""
    import backtrack
    records, times = [], {}
    for mode, k, greedy in (("greedy", 1, True), ("sampled", n, False)):
        per_batch = max(1, batch_seqs // k)
        t_mode = time.time()
        for i in range(0, len(tasks), per_batch):
            chunk = [t for t in tasks[i:i + per_batch] for _ in range(k)]
            texts = [tok.apply_chat_template(harness.prompt_veri(t), tokenize=False, add_generation_prompt=True)
                     + PREFILL for t in chunk]
            rows = backtrack.decode(model, tok, texts, chunk, level, strs, eos_ids, temperature, greedy, budget,
                                    max_new=max_new_tokens)
            for row in rows:
                text = PREFILL + row.text
                records.append({"task": row.task["name"], "mode": mode, "level": level, "backtrack": budget,
                                "text": text, "grade": harness.grade_veri(text, row.task), "cd": row.stats()})
        times[mode] = round(time.time() - t_mode, 1)
    return records, times


def summarize(records, times, n_tasks):
    s = {"seconds": times}
    for mode in ("greedy", "sampled"):
        rs = [r for r in records if r["mode"] == mode]
        per = {}
        for r in rs:
            per.setdefault(r["task"], []).append(r["grade"]["passed"])
        kinds = Counter(r["grade"]["errors"][0]["kind"] if r["grade"]["errors"] and not r["grade"]["check"]
                        else ("ok" if r["grade"]["check"] else "other") for r in rs)
        s[mode] = {
            "pass@1": sum(sum(v) / len(v) for v in per.values()) / n_tasks,
            "n": len(rs),
            "compile_rate": sum(r["grade"]["check"] for r in rs) / len(rs),
            "first_error_kinds": {k: v / len(rs) for k, v in kinds.items()},
            "tokens_mean": sum(r["cd"]["tokens"] for r in rs) / len(rs),
            "off_top_steps_per_program": sum(r["cd"]["off_top_steps"] for r in rs) / len(rs),
            "share_tokens_off_top": sum(r["cd"]["off_top_steps"] for r in rs) / max(1, sum(r["cd"]["tokens"] for r in rs)),
            "programs_with_any_intervention": sum(r["cd"]["off_top_steps"] > 0 for r in rs) / len(rs),
            "ended": dict(Counter(r["cd"]["ended"] for r in rs)),
            "check_s_per_program": sum(r["cd"]["check_s"] for r in rs) / len(rs),
            "wall_s_per_program": times[mode] / len(rs),
        }
        if rs and "backtracks" in rs[0]["cd"]:
            s[mode]["backtracks_per_program"] = sum(r["cd"]["backtracks"] for r in rs) / len(rs)
            s[mode]["programs_with_backtrack"] = sum(r["cd"]["backtracks"] > 0 for r in rs) / len(rs)
            s[mode]["discarded_tokens_per_program"] = sum(r["cd"]["discarded_tokens"] for r in rs) / len(rs)
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="name used in the output files (base, rl1, ...)")
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--levels", default="none,syntax,scope,types")
    ap.add_argument("--split", default="test")
    ap.add_argument("--n_samples", type=int, default=8)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--max_new_tokens", type=int, default=512)
    ap.add_argument("--limit", type=int, default=None, help="first N tasks only (smoke test)")
    ap.add_argument("--backtrack", type=int, default=0,
                    help="backtracking budget per program (0: HF generate, no backtracking; see backtrack.py)")
    a = ap.parse_args()

    torch.cuda.set_per_process_memory_fraction(0.75)
    tok = AutoTokenizer.from_pretrained(MODEL, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16, device_map="cuda")
    if a.adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, a.adapter).merge_and_unload()
    model.eval()
    eos_ids = model.generation_config.eos_token_id
    eos_ids = [eos_ids] if isinstance(eos_ids, int) else list(eos_ids)
    strs = vocab_strings(tok, model.get_output_embeddings().weight.shape[0])
    tasks = harness.load_tasks()[a.split][: a.limit]
    for level in a.levels.split(","):
        torch.manual_seed(0)
        t0 = time.time()
        if a.backtrack:
            records, times = run_level_bt(model, tok, tasks, level, strs, eos_ids, a.n_samples, a.temperature,
                                          a.max_new_tokens, a.backtrack)
        else:
            records, times = run_level(model, tok, tasks, level, strs, eos_ids, a.n_samples, a.temperature,
                                       a.max_new_tokens)
        summ = summarize(records, times, len(tasks))
        summ.update(model=a.model, adapter=a.adapter, level=level, backtrack=a.backtrack, split=a.split,
                    n_tasks=len(tasks))
        tagl = level + (f"bt{a.backtrack}" if a.backtrack else "")
        name = f"results/v3cd_{a.model}_{tagl}_veri_{a.split}" + (f"_limit{a.limit}" if a.limit else "")
        with open(name + ".json", "w") as fh:
            json.dump(summ, fh, indent=1)
        with open(name + "_samples.jsonl", "w") as fh:
            for r in records:
                fh.write(json.dumps(r) + "\n")
        print(json.dumps({"model": a.model, "level": level, "seconds": round(time.time() - t0, 1),
                          "greedy": round(summ["greedy"]["pass@1"], 3), "sampled": round(summ["sampled"]["pass@1"], 3),
                          "compile_sampled": round(summ["sampled"]["compile_rate"], 3),
                          "dead_ends": summ["sampled"]["ended"].get("dead_end", 0),
                          "max_tokens": summ["sampled"]["ended"].get("max_tokens", 0) + summ["sampled"]["ended"].get("max_steps", 0),
                          "backtracks": round(summ["sampled"].get("backtracks_per_program", 0), 2)}), flush=True)


if __name__ == "__main__":
    main()
