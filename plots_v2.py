"""Figures for REPORT_V2.md (PNG files in figures/v2/)."""
from __future__ import annotations

import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from plots import BLUE, GRAY, GREEN, INK, LIGHTBLUE, ORANGE

os.makedirs("figures/v2", exist_ok=True)
MODELS = [("v1_base_veri_test", "Base"), ("v1_rl_veri_test", "Run 1"), ("v1_rl3_veri_test", "Run 3"),
          ("v1_rl4c_veri_test", "Run 4c")]


def hbars(ax, rows, specs, xlabel):
    """rows: [(label, {metric: {share, lo, hi}})]; specs: [(metric, color, legend)]"""
    h = 0.8 / len(specs)
    for j, (metric, color, legend) in enumerate(specs):
        for i, (_, d) in enumerate(rows):
            m = d[metric]
            if m.get("share") is None:
                continue
            y = i - 0.4 + h * (j + 0.5)
            ax.barh(y, 100 * m["share"], height=h * 0.95, color=color, label=legend if i == 0 else None)
            ax.errorbar(100 * m["share"], y, xerr=[[100 * (m["share"] - m["lo"])], [100 * (m["hi"] - m["share"])]],
                        color=INK, lw=0.8, capsize=2)
    ax.set_yticks(range(len(rows)), [r[0] for r in rows])
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xlabel(xlabel)
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False, fontsize=8)


def static():
    s = json.load(open("results/v2_static_stats.json"))["tags"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    rows = [(lab, s[tag]["all"]) for tag, lab in MODELS]
    hbars(axes[0], rows, [("wrong_caught_statically", GREEN, "caught statically (confirmed input)"),
                          ("wrong_flagged_at_run_time", GRAY, "flagged at run time on the tests"),
                          ("wrong_proved", ORANGE, "PROVED against a weak spec")],
          "Wrong programs that compile, % (95% CI over tasks)")
    hbars(axes[1], rows, [("correct_proved", BLUE, "PROVED"), ("correct_unknown", LIGHTBLUE, "UNKNOWN"),
                          ("correct_warned", ORANGE, "a possible error is reported")],
          "Correct programs, % (0 are REFUTED)")
    fig.tight_layout()
    fig.savefig("figures/v2/static_check.png")


def phase_b():
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
    for ax, (prefix, title) in zip(axes, (("v2", "Run 1 adapter"), ("v2base", "Base model"))):
        st = json.load(open(f"results/{prefix}_stats.json"))["tags"]
        arms = [(f"{prefix}_init_veri_test", "initial program"), (f"{prefix}_keep_a_veri_test", "(a) no information"),
                (f"{prefix}_keep_b_veri_test", "(b) examples run"), (f"{prefix}_keep_c_veri_test", "(c) compiler summary"),
                (f"{prefix}_keep_d_veri_test", "(d) b + c")]
        for i, (tag, lab) in enumerate(arms):
            for j, (metric, color) in enumerate((("greedy_pass", BLUE), ("sampled_pass", LIGHTBLUE))):
                m = st[tag][metric]["all"]
                y = i - 0.2 + 0.4 * j
                ax.barh(y, 100 * m["mean"], height=0.38, color=color,
                        label=(metric.split("_")[0] if i == 0 else None))
                ax.errorbar(100 * m["mean"], y, xerr=[[100 * (m["mean"] - m["lo"])], [100 * (m["hi"] - m["mean"])]],
                            color=INK, lw=0.8, capsize=2)
        ax.set_yticks(range(len(arms)), [a[1] for a in arms])
        ax.invert_yaxis()
        ax.set_xlim(0, 100)
        ax.grid(axis="y", visible=False)
        ax.set_title(title, fontsize=10, color=INK, loc="left")
        ax.set_xlabel("pass@1 after one revision, % (95% CI over tasks)")
        ax.legend(loc="upper right", frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig("figures/v2/phase_b.png")


def phase_c():
    from plots import rolling
    rows = [json.loads(l) for l in open("runs/grpo_5/rewards.jsonl")]
    steps = [r["step"] for r in rows]

    def share(r, num, den):
        d = [i for i, v in enumerate(r["verdicts"]) if den(r, i)]
        return sum(num(r, i) for i in d) / len(d) if d else float("nan")
    proved = lambda r, i: r["verdicts"][i] == "PROVED"
    comp = lambda r, i: r["check"][i]
    series = [("passing all tests (all completions)", [sum(r["passed"]) / len(r["passed"]) for r in rows], GRAY),
              ("PROVED, among passing completions", [share(r, proved, lambda r, i: comp(r, i) and r["passed"][i]) for r in rows], BLUE),
              ("PROVED, among failing completions", [share(r, proved, lambda r, i: comp(r, i) and not r["passed"][i]) for r in rows], ORANGE)]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    ax = axes[0]
    for lab, ys, color in series:
        ys2 = [y for y in ys]
        clean = [(x, y) for x, y in zip(steps, ys2) if y == y]
        ax.plot([x for x, _ in clean], rolling([y for _, y in clean], 20), color=color, lw=1.4, label=lab)
    ax.set_ylim(0, 1.3)
    ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_xlabel("GRPO step (rolling mean over 20 steps)")
    ax.set_title("Run 5 training (reward v5)", fontsize=10, color=INK, loc="left")
    ax.legend(frameon=False, fontsize=8, loc="upper left", ncol=1)
    d = json.load(open("results/v2_phase_c.json"))
    ax = axes[1]
    rows_ = [("pass (all programs)", "all", "pass_all_programs"), ("PROVED and correct", "all", "proved_and_correct_all_programs"),
             ("PROVED | correct, strong spec", "strong", "proved_among_correct"),
             ("PROVED | correct, weak spec", "weak", "proved_among_correct"),
             ("PROVED | wrong, weak spec", "weak", "proved_among_wrong")]
    for i, (lab, sub, key) in enumerate(rows_):
        for j, (run, color) in enumerate((("run1", LIGHTBLUE), ("run5", BLUE))):
            m = d[sub][key][run]
            if m["share"] is None:
                continue
            y = i - 0.2 + 0.4 * j
            ax.barh(y, 100 * m["share"], height=0.38, color=color, label=("Run 1" if run == "run1" else "Run 5") if i == 0 else None)
            ax.errorbar(100 * m["share"], y, xerr=[[100 * (m["share"] - m["ci"][0])], [100 * (m["ci"][1] - m["share"])]],
                        color=INK, lw=0.8, capsize=2)
    ax.set_yticks(range(len(rows_)), [r[0] for r in rows_])
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("% of programs, v1 test set (95% CI over tasks)")
    ax.legend(loc="lower right", frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig("figures/v2/phase_c.png")


if __name__ == "__main__":
    import sys
    if sys.argv[1:] == ["phase_c"]:
        phase_c()
        print("ok phase_c")
        raise SystemExit
    for f in (static, phase_b):
        f()
        print("ok", f.__name__)
