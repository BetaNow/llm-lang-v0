"""Figures for REPORT_V3.md (PNG files in figures/v3/).

    python plots_v3.py   # needs results/v3_select.json, results/v3_cd.json, results/v3_cd_select.json
"""
from __future__ import annotations

import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from plots import BLUE, GRAY, GREEN, INK, LIGHTBLUE, ORANGE

os.makedirs("figures/v3", exist_ok=True)


def _bar(ax, y, b, color, h, label=None):
    ax.barh(y, 100 * b["mean"], height=h * 0.92, color=color, label=label)
    ax.errorbar(100 * b["mean"], y, xerr=[[100 * (b["mean"] - b["lo"])], [100 * (b["hi"] - b["mean"])]],
                color=INK, lw=0.8, capsize=2)


def selection():
    d = json.load(open("results/v3_select.json"))["models"]
    models = ["Base", "Run 1", "Run 3", "Run 4c", "Run 5", "Python base"]
    veri = [("random sample (pass@1)", GRAY, "random sample (= pass@1)"),
            ("static: rank by verdict", BLUE, "static verdict (Veri) / defines the function (Python)"),
            ("generated: static filter + no error + vote", GREEN, "+ generated inputs: run-time checks + vote"),
            ("examples: pass visible examples, then rank by verdict", ORANGE, "+ visible examples"),
            ("oracle (pass@8)", LIGHTBLUE, "oracle (pass@8)")]
    py = {"random sample (pass@1)": "random sample (pass@1)",
          "static: rank by verdict": "static: defines the function, random",
          "generated: static filter + no error + vote": "generated: spec check at run time + vote",
          "examples: pass visible examples, then rank by verdict": "examples: pass visible examples, random",
          "oracle (pass@8)": "oracle (pass@8)"}
    fig, ax = plt.subplots(figsize=(9, 7))
    h = 0.8 / len(veri)
    for i, m in enumerate(models):
        for j, (rule, color, leg) in enumerate(veri):
            key = py[rule] if m == "Python base" else rule
            _bar(ax, i - 0.4 + h * (j + 0.5), d[m][key]["all"], color, h, leg if i == 0 else None)
    ax.set_yticks(range(len(models)), models)
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("pass@1 of the selected program, v1 test set (55 tasks, 95% CI over tasks)")
    ax.set_title("Step 1: picking one of 8 saved samples", fontsize=10, color=INK, loc="left")
    ax.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.45, -0.1), ncol=2)
    fig.tight_layout()
    fig.savefig("figures/v3/selection.png")


def constrained():
    d = json.load(open("results/v3_cd.json"))
    levels = ["none", "syntax", "scope", "types"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 5))
    for ax, mode in zip(axes, ("greedy", "sampled")):
        x = range(len(levels))
        for label, color in (("Base", ORANGE), ("Run 1", BLUE)):
            res = d["models"][label]
            ys = [100 * res[lv][mode]["pass@1"]["mean"] for lv in levels]
            lo = [100 * res[lv][mode]["pass@1"]["lo"] for lv in levels]
            hi = [100 * res[lv][mode]["pass@1"]["hi"] for lv in levels]
            ax.plot(x, ys, "-o", color=color, label=f"Veri {label}")
            ax.fill_between(x, lo, hi, color=color, alpha=0.12, lw=0)
            cr = [100 * res[lv][mode]["errors"].get("compiles", 0) for lv in levels]
            ax.plot(x, cr, ":", color=color, lw=1, label=f"Veri {label}: share that compiles")
            if all(lv + "bt8" in res for lv in levels[1:]):
                yb = [100 * res[lv + "bt8"][mode]["pass@1"]["mean"] for lv in levels[1:]]
                ax.plot(list(x)[1:], yb, "--s", color=color, ms=4, lw=1.2, label=f"Veri {label}, with backtracking")
        p = d["python_base"][mode]
        ax.axhline(100 * p["mean"], color=GRAY, ls="--", lw=1, label="Python base (unconstrained)")
        ax.set_xticks(list(x), ["none", "syntax", "+ scope", "+ types"])
        ax.set_ylim(0, 100)
        ax.set_xlabel("constraint level")
        ax.set_title(f"{mode} decoding: pass@1 (line, 95% CI) and share that compiles (dotted)", fontsize=9,
                     color=INK, loc="left")
    axes[0].set_ylabel("% of programs / tasks")
    h, l = axes[1].get_legend_handles_labels()
    fig.legend(h, l, frameon=False, fontsize=8, loc="lower center", ncol=4)
    fig.subplots_adjust(bottom=0.27)
    fig.savefig("figures/v3/constrained.png")


def combined():
    d = json.load(open("results/v3_cd_select.json"))["models"]
    rules = [("random sample (pass@1)", GRAY, "random sample"), ("static: rank by verdict", BLUE, "static verdict"),
             ("generated: static filter + no error + vote", GREEN, "+ generated inputs"),
             ("oracle (pass@8)", LIGHTBLUE, "oracle (pass@8)")]
    wanted = ["Base, none", "Base, types", "Base, types+bt", "Run 1, none", "Run 1, types", "Run 1, types+bt"]
    rows = [m for m in wanted if m in d] or [m for m in d if m != "Python base"]
    fig, ax = plt.subplots(figsize=(9, 0.55 * len(rows) + 1.6))
    h = 0.8 / len(rules)
    for i, m in enumerate(rows):
        for j, (rule, color, leg) in enumerate(rules):
            _bar(ax, i - 0.4 + h * (j + 0.5), d[m][rule]["all"], color, h, leg if i == 0 else None)
    p = d["Python base"]
    ax.axvline(100 * p["random sample (pass@1)"]["all"]["mean"], color=GRAY, ls="--", lw=1)
    ax.axvline(100 * p["generated: spec check at run time + vote"]["all"]["mean"], color=GREEN, ls="--", lw=1)
    ax.text(100 * p["random sample (pass@1)"]["all"]["mean"], -0.75, "Python base", fontsize=7, color=GRAY, ha="center")
    ax.text(100 * p["generated: spec check at run time + vote"]["all"]["mean"], -0.75, "Python + run-time spec + vote",
            fontsize=7, color=GREEN, ha="center")
    ax.set_yticks(range(len(rows)), rows)
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("pass@1 of the selected program, v1 test set (95% CI over tasks)")
    ax.set_title("Step 3: constrained sampling (8 samples) + selection", fontsize=10, color=INK, loc="left")
    ax.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.45, -0.14), ncol=4)
    fig.tight_layout()
    fig.savefig("figures/v3/combined.png")


if __name__ == "__main__":
    import sys
    for f in (selection, constrained, combined):
        if len(sys.argv) == 1 or f.__name__ in sys.argv[1:]:
            f()
            print("ok", f.__name__)
