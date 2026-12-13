"""Report figures (PNG files in figures/)."""
from __future__ import annotations

import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

RUN = "runs/grpo"
os.makedirs("figures", exist_ok=True)
INK, MUTED, GRID = "#1f2328", "#59636e", "#d8dee4"
BLUE, ORANGE, GREEN, GRAY = "#2f6fdb", "#e07b39", "#2e9e5b", "#8c959f"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "figure.dpi": 130})


def rolling(xs, k=10):
    out = []
    for i in range(len(xs)):
        w = xs[max(0, i - k + 1):i + 1]
        out.append(sum(w) / len(w))
    return out


def reward_curve():
    hist = [h for h in json.load(open(f"{RUN}/log_history.json")) if "reward" in h]
    steps = [h["step"] for h in hist]
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    r = [h["reward"] for h in hist]
    ax.plot(steps, r, color=BLUE, alpha=0.25, lw=1)
    ax.plot(steps, rolling(r), color=BLUE, lw=2, label="Mean reward (max 1.0)")
    fp = [h.get("frac_full_pass") for h in hist]
    if all(v is not None for v in fp):
        ax.plot(steps, rolling(fp), color=GREEN, lw=2, label="Share of programs passing all tests")
    ck = [h.get("rewards/r_check/mean") for h in hist]
    if all(v is not None for v in ck):
        ax.plot(steps, rolling([v / 0.2 for v in ck]), color=ORANGE, lw=2, label="Share passing the static checker")
    ax.set_xlabel("GRPO step (32 completions per step)")
    ax.set_ylim(0, 1.02)
    ax.set_title("GRPO training on the Veri training tasks (rolling mean over 10 steps)", fontsize=10, color=INK, loc="left")
    ax.legend(frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig("figures/courbe_recompense.png")


def pass_at_1():
    def get(tag, lang, split):
        p = f"results/{tag}_{lang}_{split}.json"
        return json.load(open(p)) if os.path.exists(p) else None

    rows = [("Veri\nbefore RL", get("base", "veri", "test"), BLUE),
            ("Veri\nafter RL", get("rl", "veri", "test"), GREEN),
            ("Python\n(same model)", get("base", "py", "test"), GRAY)]
    rows = [r for r in rows if r[1]]
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.8), sharey=True)
    for ax, mode, title in ((axes[0], "greedy", "greedy pass@1"), (axes[1], "sampled", "sampled pass@1 (T=0.8, n=8)")):
        vals = [r[1][mode]["pass@1"] * 100 for r in rows]
        bars = ax.bar(range(len(rows)), vals, color=[r[2] for r in rows], width=0.6)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 1.5, f"{v:.0f}%", ha="center", color=INK, fontsize=10)
        ax.set_xticks(range(len(rows)), [r[0] for r in rows])
        ax.set_title(title, fontsize=10, color=INK, loc="left")
        ax.set_ylim(0, 105)
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("Test tasks solved (%)")
    n = rows[0][1]["n_tasks"]
    fig.suptitle(f"pass@1 on the {n} test tasks (never seen in training)", fontsize=10, color=INK, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig("figures/pass_at_1.png")


def vram_time():
    steps = [json.loads(l) for l in open(f"{RUN}/steps.jsonl")]
    fig, ax = plt.subplots(figsize=(7.5, 3.4))
    ax.plot([s["step"] for s in steps], [s["step_s"] for s in steps], color=BLUE, lw=1.2)
    ax.set_xlabel("GRPO step")
    ax.set_ylabel("Step duration (s)")
    ax2 = ax.twinx()
    ax2.plot([s["step"] for s in steps], [s["max_reserved_gb"] for s in steps], color=ORANGE, lw=1.5)
    ax2.set_ylabel("Peak VRAM reserved by PyTorch (GB)", color=ORANGE)
    ax2.grid(False)
    ax2.set_ylim(0, 16.5)
    ax.set_title("Training cost on the RTX 5080 (16 GB)", fontsize=10, color=INK, loc="left")
    fig.tight_layout()
    fig.savefig("figures/vram_temps.png")


if __name__ == "__main__":
    for f in (pass_at_1, reward_curve, vram_time):
        try:
            f()
            print("ok", f.__name__)
        except FileNotFoundError as e:
            print("missing", f.__name__, e)
