"""Constrained decoding with backtracking (v3, used by constrained.py --backtrack N).

HF generate cannot take tokens back, so this is a hand-written batched decoding loop over a KV cache.

Taking tokens back. Every row has its own list of kept tokens; every token it was fed has a column in the shared
KV cache. To go back to a shorter prefix, the row's columns for the removed tokens are hidden in the attention
mask (they stay in the cache, invisible), the last kept token is hidden too and fed again: the next forward pass
gives the exact next-token distribution of the shorter prefix. Positions are counted over visible tokens only.
The token that started the abandoned path is banned at that position, so the model must try something else.

When to go back (a row has a budget of N backtracks; level "none" never goes back):
  * a dead end: no viable candidate;
  * a trap: the constraint keeps removing most of the model's probability. Every step, the probability mass of
    the rejected candidates is recorded; when it sums to PRESSURE over the last WINDOW steps, the row goes back;
  * a trap at the end: the closing fence or end-of-sequence was refused REFUSALS times while no new line of code
    was written (the model fills the block with comments because it cannot close it).

Where to go back to:
  * if the closing fence or end-of-sequence was refused and the code, as it stands, parses: to the
    start of the first line with a final checker error (e.g. a call to a function that is never defined);
  * otherwise to the start of the current line, then one more line each time the row is trapped again without
    having passed its previous furthest line. Comment and blank lines are skipped; the `def` line is never removed.
The cut is placed at the token holding the first non-space character of the target line.

Sampling stays the model's own: temperature T over the logits after the repetition penalty (1.1, as in
evaluate.py), argmax for greedy; only drawn candidates are checked by veri_prefix.
"""
from __future__ import annotations

import time
from collections import deque

import torch

import harness
import veri
import veri_prefix as vp

WINDOW = 16
PRESSURE = 2.5
REFUSALS = 3       # refused closing fences / end-of-sequence while no new line of code was written
REP_PENALTY = 1.1


class BTRow:
    def __init__(self, task, prompt_ids, prompt_col):
        self.task = task
        self.prompt_ids = prompt_ids          # visible prompt tokens (no padding)
        self.prompt_col = prompt_col          # cache column of the last prompt token
        self.seq: list[int] = []              # kept generated tokens
        self.starts: list[int] = []           # start of each token in self.text
        self.cols: list[int] = []             # cache column of each fed token of seq
        self.text = ""                        # code (+ start of the closing fence)
        self.code, self.fence = "", None
        self.bans: dict[int, set] = {}
        self.window = deque(maxlen=WINDOW)    # (rejected mass, end refused) per step
        self.backtracks = 0
        self.depth = 0
        self.trap_lines = -1                  # complete lines when last trapped
        self.discarded = 0
        self.done = False
        self.ended = "max_tokens"
        self.steps = self.off_top = self.rejected = 0
        self.check_s = 0.0
        self._complete = {}
        self.refeed = None                    # token to feed again after a backtrack
        self.hide: list[int] = []             # cache columns to hide before the re-feed
        self.n_visible = len(prompt_ids)
        self.ref_code_lines, self.refusals = 0, 0  # closing refusals since the code last changed size

    def stats(self):
        return {"tokens": len(self.seq), "steps": self.steps, "off_top_steps": self.off_top,
                "rejected": self.rejected, "ended": self.ended, "check_s": round(self.check_s, 4),
                "backtracks": self.backtracks, "discarded_tokens": self.discarded}


def _code_lines(code):
    """Complete lines that hold code (not blank, not a comment)."""
    return sum(1 for l in code.split("\n")[:-1] if l.strip() and not l.strip().startswith("#"))


def _split(text):
    if "`" in text:
        k = text.index("`")
        return text[:k], text[k:]
    return text, None


def _error_line(code, level, task):
    """First line with a final checker error of the code as it stands (scope/types), or None."""
    if level not in ("scope", "types"):
        return None
    try:
        prog = veri.parse(code)
    except (veri.VeriError, RecursionError):
        return None
    if level == "types":
        spec = harness.task_func(task)
        f = prog.funcs.get(task["name"])
        if f is not None and f.params == spec.params and f.ret == spec.ret:
            have = {c.text for c in f.contracts}
            f.contracts = f.contracts + [c for c in spec.contracts if c.text not in have]
    lines = [e.line for e in veri.check(prog) if e.kind != "missing_return" and vp._final_error(e, level, True)]
    return min(lines) if lines else None


class Decoder:
    def __init__(self, level, strs, eos_ids, temperature, greedy, budget):
        self.level, self.strs, self.eos_ids = level, strs, set(eos_ids)
        self.T, self.greedy, self.budget = temperature, greedy, budget

    # same acceptance rule as constrained.VeriConstraint
    def complete(self, row, code):
        if code not in row._complete:
            row._complete[code] = vp.complete_ok(code, self.level, row.task)
        return row._complete[code]

    def accept(self, row, c):
        if c in self.eos_ids:
            return self.level == "none" or row.fence is not None or self.complete(row, row.code)
        s = self.strs[c]
        if not s:
            return self.level == "none"
        if row.fence is not None:
            f = row.fence + s
            return self.level == "none" or f.startswith("```") or "```".startswith(f)
        full = row.code + s
        if "`" in full:
            code, f = _split(full)
            return self.level == "none" or ((f.startswith("```") or "```".startswith(f)) and self.complete(row, code))
        return self.level == "none" or vp.viable(full, self.level)

    def candidates(self, probs):
        if self.greedy:
            for c in torch.topk(probs, 2048).indices.tolist():
                yield c
            return
        tried = set()
        for _ in range(64):
            if float(probs.sum()) <= 0:
                return
            c = int(torch.multinomial(probs, 1))
            yield c
            tried.add(c)
        for c in torch.topk(probs, 2048).indices.tolist():
            if c not in tried and float(probs[c]) > 0:
                yield c

    def pick(self, row, logits):
        """A token id, or None for a dead end. Records the rejected probability mass of this step."""
        t0 = time.perf_counter()
        probs = torch.softmax(logits / (1.0 if self.greedy else self.T), dim=-1)
        for b in row.bans.get(len(row.seq), ()):
            probs[b] = 0.0
        total = float(probs.sum()) or 1.0
        mass, end_refused, first, chosen = 0.0, False, True, None
        for c in self.candidates(probs):
            if self.accept(row, c):
                chosen = c
                break
            row.rejected += 1
            if first:
                row.off_top += 1
            first = False
            if c in self.eos_ids or (self.strs[c] and "`" in self.strs[c]):
                end_refused = True
            mass += float(probs[c]) / total
            probs[c] = 0.0
        row.check_s += time.perf_counter() - t0
        row.window.append((mass, end_refused))
        n_code = _code_lines(row.code)
        if n_code != row.ref_code_lines:
            row.ref_code_lines, row.refusals = n_code, 0
        row.refusals += end_refused
        return chosen

    # --- going back ---------------------------------------------------------
    def trapped(self, row):
        return self.level != "none" and row.backtracks < self.budget and \
            (sum(m for m, _ in row.window) >= PRESSURE or row.refusals >= REFUSALS)

    def target_line(self, row):
        lines = row.code.split("\n")
        cur = len(lines)                       # 1-based number of the (unfinished) current line
        complete_lines = cur - 1
        if row.refusals or any(e for _, e in row.window):
            el = _error_line(row.code, self.level, row.task)
            if el is not None and el < cur:
                return max(2, el)
        row.depth = row.depth + 1 if complete_lines <= row.trap_lines else 1
        row.trap_lines = max(row.trap_lines, complete_lines)
        k, steps = cur, row.depth - 1
        while k > 2:
            s = lines[k - 1].strip()
            if s and not s.startswith("#"):
                if steps == 0:
                    break
                steps -= 1
            k -= 1
        return max(2, k)

    def backtrack(self, row, dead_end):
        """Cut the row back; False if not allowed (budget, level none, nothing to cut)."""
        if row.backtracks >= self.budget or self.level == "none" or not row.seq:
            return False
        n = len(row.seq)
        if dead_end and not self.trapped(row):
            j = n - 1                          # drop the last token only
        else:
            line = self.target_line(row)
            lines = row.text.split("\n")
            c = sum(len(l) + 1 for l in lines[: line - 1])
            if line - 1 < len(lines):
                c += len(lines[line - 1]) - len(lines[line - 1].lstrip(" "))
            ends = row.starts[1:] + [len(row.text)]
            j = next((i for i in range(n) if row.starts[i] <= c < ends[i]), n - 1)
        cut_char = row.starts[j]
        row.bans = {p: s for p, s in row.bans.items() if p <= j}
        row.bans.setdefault(j, set()).add(row.seq[j])
        row.discarded += n - j
        row.backtracks += 1
        row.window.clear()
        row.refusals = 0
        if j > 0:
            row.hide = row.cols[j - 1:]        # the removed tokens and the last kept one (fed again)
            row.refeed = row.seq[j - 1]
            row.cols = row.cols[: j - 1]
        else:
            row.hide = row.cols[:] + [row.prompt_col]
            row.refeed = row.prompt_ids[-1]
            row.cols = []
        row.seq, row.starts = row.seq[:j], row.starts[:j]
        row.text = row.text[:cut_char]
        row.code, row.fence = _split(row.text)
        return True

    def take(self, row, c):
        row.steps += 1
        if c in self.eos_ids:
            row.done, row.ended = True, "eos"
            return
        row.starts.append(len(row.text))
        row.seq.append(c)
        row.text += self.strs[c] or ""
        row.code, row.fence = _split(row.text)
        if row.fence is not None and row.fence.startswith("```"):
            row.done, row.ended = True, "fence"


def _penalize(logits, rows):
    """Repetition penalty over each row's visible tokens (prompt + kept generated tokens), as HF applies it."""
    for b, row in enumerate(rows):
        if row.done:
            continue
        ids = torch.tensor(sorted(set(row.prompt_ids) | set(row.seq)), device=logits.device)
        sc = logits[b].gather(0, ids)
        logits[b].scatter_(0, ids, torch.where(sc < 0, sc * REP_PENALTY, sc / REP_PENALTY))


@torch.no_grad()
def decode(model, tok, texts, tasks, level, strs, eos_ids, temperature, greedy, budget, max_new=512,
           max_steps=1024):
    """texts/tasks: one per row (rows already repeated for sampling). Returns the rows (text, stats)."""
    dev = model.device
    enc = tok(texts, return_tensors="pt", padding=True).to(dev)
    ids, am = enc["input_ids"], enc["attention_mask"]
    B, L = ids.shape
    rows = [BTRow(tasks[b], [int(x) for x, m in zip(ids[b].tolist(), am[b].tolist()) if m], L - 1) for b in range(B)]
    pos = (am.cumsum(-1) - 1).clamp(min=0)
    out = model(input_ids=ids, attention_mask=am, position_ids=pos, use_cache=True, logits_to_keep=1)
    past, logits = out.past_key_values, out.logits[:, -1, :].float()
    mask = am.clone()
    dec = Decoder(level, strs, eos_ids, temperature, greedy, budget)
    pad = tok.pad_token_id
    for _ in range(max_steps):
        _penalize(logits, rows)
        feed = []                              # per row: None, ("tok", id) or ("refeed", id)
        for b, row in enumerate(rows):
            if row.done:
                feed.append(None)
                continue
            if len(row.seq) >= max_new:
                row.done, row.ended = True, "max_tokens"
                feed.append(None)
                continue
            c = dec.pick(row, logits[b])
            if c is not None and dec.trapped(row) and dec.backtrack(row, False):
                feed.append(("refeed", row.refeed))
            elif c is not None:
                dec.take(row, c)
                feed.append(None if row.done else ("tok", c))
            elif dec.backtrack(row, True):
                feed.append(("refeed", row.refeed))
            else:
                row.done, row.ended = True, "dead_end"
                feed.append(None)
        if all(r.done for r in rows):
            break
        col = mask.shape[1]
        inp = torch.full((B, 1), pad, dtype=torch.long, device=dev)
        newcol = torch.zeros((B, 1), dtype=mask.dtype, device=dev)
        posn = torch.zeros((B, 1), dtype=torch.long, device=dev)
        for b, (row, f) in enumerate(zip(rows, feed)):
            if f is None:
                continue
            kind, t = f
            if kind == "refeed":
                for h in row.hide:
                    if mask[b, h]:
                        mask[b, h] = 0
                        row.n_visible -= 1
                row.hide = []
                if row.seq:
                    row.cols.append(col)       # the re-fed last kept token now lives in this column
                else:
                    row.prompt_col = col
            else:
                row.cols.append(col)
            inp[b, 0] = t
            newcol[b, 0] = 1
            posn[b, 0] = row.n_visible
            row.n_visible += 1
        mask = torch.cat([mask, newcol], dim=1)
        out = model(input_ids=inp, attention_mask=mask, position_ids=posn, past_key_values=past, use_cache=True)
        past, logits = out.past_key_values, out.logits[:, -1, :].float()
    for r in rows:
        if not r.done:
            r.ended = "max_steps"
    return rows
