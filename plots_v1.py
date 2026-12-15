"""Figures for REPORT_V1.md (PNG files in figures/v1/)."""
from __future__ import annotations

import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from plots import BLUE, GRAY, GREEN, INK, LIGHTBLUE, MUTED, ORANGE, rolling

os.makedirs("figures/v1", exist_ok=True)

LABELS = [
    ("v1_base_py_test", "Base, Python"),
    ("v1_base_veri_test", "Base, Veri (prompt v1)"),
    ("v1_base_p3_veri_test", "Base, Veri (prompt v3)"),
    ("v1_rl_veri_test", "Run 1 (reward v1)"),
    ("v1_rl2_veri_test", "Run 2 (reward v2)"),
    ("v1_sft_p3_veri_test", "Warm-up v0 (hand-written)"),
    ("v1_rl3_veri_test", "Run 3 (reward v3)"),
    ("v1_sft4_veri_test", "Warm-up v1 (self-generated)"),
    ("v1_rl4a_veri_test", "Run 4a (v3, beta 0)"),
    ("v1_rl4b_veri_test", "Run 4b (v4, beta 0)"),
    ("v1_rl4c_veri_test", "Run 4c (v4, beta 0.1)"),
]
RUNS = [("runs/grpo_4a", "4a: reward v3, beta 0", GRAY),
        ("runs/grpo_4b", "4b: reward v4, beta 0", BLUE),
        ("runs/grpo_4c", "4c: reward v4, beta 0.1", ORANGE)]
STATS = json.load(open("results/v1_stats.json"))["tags"]


def bars(ax, rows, metric, color, offset, label):
    for i, (tag, _) in enumerate(rows):
        m = STATS[tag].get(metric, {}).get("all")
        if not m:
            continue
        y = i + offset
        ax.barh(y, 100 * m["mean"], height=0.36, color=color, label=label if i == 0 else None)
        ax.errorbar(100 * m["mean"], y, xerr=[[100 * (m["mean"] - m["lo"])], [100 * (m["hi"] - m["mean"])]],
                    color=INK, lw=0.9, capsize=2)


def hbar_figure(rows, specs, xlim, xlabel, out):
    fig, ax = plt.subplots(figsize=(8, 0.42 * len(rows) + 1.2))
    for metric, color, offset, label in specs:
        bars(ax, rows, metric, color, offset, label)
    ax.set_yticks(range(len(rows)), [r[1] for r in rows])
    ax.invert_yaxis()
    ax.set_xlim(*xlim)
    ax.set_xlabel(xlabel)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False, fontsize=8)
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    fig.savefig(out)


def pass_at_1():
    rows = [r for r in LABELS if r[0] in STATS]
    hbar_figure(rows, [("greedy_pass", BLUE, -0.19, "greedy"), ("sampled_pass", LIGHTBLUE, 0.19, "sampled (8 samples)")],
                (0, 100), "pass@1 on the v1 test set (55 tasks), %, with 95% bootstrap CI over tasks",
                "figures/v1/pass_at_1.png")


def contracts():
    rows = [r for r in LABELS if "wrong_output_rejection" in STATS.get(r[0], {})]
    hbar_figure(rows, [("result_clause", LIGHTBLUE, -0.19, "programs with an own clause on result"),
                       ("wrong_output_rejection", GREEN, 0.19, "wrong outputs rejected by own sound clauses")],
                (0, 60), "Sampled programs on the v1 test set, % (per-task means, 95% bootstrap CI)",
                "figures/v1/contracts.png")


def run4_curves():
    fig, axes = plt.subplots(2, 2, figsize=(9, 5.6), sharex=True)
    panels = [("Mean reward", lambda r: sum(r["rewards"]) / len(r["rewards"])),
              ("Completions passing all tests", lambda r: sum(r["passed"]) / len(r["passed"])),
              ("Completions with useful own clauses (sound, score_v3 > 0)",
               lambda r: sum(c > 0 for c in r["contract_scores"]) / len(r["contract_scores"])),
              ("Completions with unsound own clauses (not logged for 4a)",
               lambda r: sum(c < 0 for c in r["contract_scores"]) / len(r["contract_scores"]))]
    for i, ((title, f), ax) in enumerate(zip(panels, axes.flat)):
        for run, label, color in RUNS:
            path = f"{run}/rewards.jsonl"
            if not os.path.exists(path) or (i == 3 and run.endswith("4a")):
                continue
            rows = [json.loads(l) for l in open(path)]
            ax.plot([r["step"] for r in rows], rolling([f(r) for r in rows], 20), color=color, lw=1.4, label=label)
        ax.set_title(title, fontsize=9, color=INK, loc="left")
    axes[0, 0].legend(frameon=False, fontsize=8)
    for ax in axes[1]:
        ax.set_xlabel("GRPO step (rolling mean over 20 steps)")
    fig.tight_layout()
    fig.savefig("figures/v1/run4_curves.png")


def vram_time():
    fig, ax = plt.subplots(figsize=(8, 3.4))
    ax2 = ax.twinx()
    for run, label, color in RUNS:
        path = f"{run}/steps.jsonl"
        if not os.path.exists(path):
            continue
        steps = [json.loads(l) for l in open(path)]
        ax.plot([s["step"] for s in steps], rolling([s["step_s"] for s in steps], 10), color=color, lw=1.2, label=label)
        ax2.plot([s["step"] for s in steps], [s["max_reserved_gb"] for s in steps], color=color, lw=1.2, ls="--")
    ax.set_xlabel("GRPO step")
    ax.set_ylabel("Step duration, s (solid)")
    ax2.set_ylabel("Peak VRAM reserved, GB (dashed)", color=MUTED)
    ax2.set_ylim(0, 16.5)
    ax2.grid(False)
    ax.legend(frameon=False, fontsize=8, loc="upper right")
    ax.set_title("Run 4: training cost on the RTX 5080 (16 GB), 90-minute limit", fontsize=10, color=INK, loc="left")
    fig.tight_layout()
    fig.savefig("figures/v1/run4_vram_time.png")


if __name__ == "__main__":
    for f in (pass_at_1, contracts, run4_curves, vram_time):
        f()
        print("ok", f.__name__)
