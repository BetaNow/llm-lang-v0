"""Report figures (PNG files in figures/)."""
from __future__ import annotations

import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

os.makedirs("figures", exist_ok=True)
INK, MUTED, GRID = "#1f2328", "#59636e", "#d8dee4"
BLUE, ORANGE, GREEN, GRAY = "#2f6fdb", "#e07b39", "#2e9e5b", "#8c959f"
LIGHTBLUE, PURPLE = "#9bbcf0", "#8a4fd1"
LIGHTTEAL, TEAL = "#8fd3c9", "#138a7e"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "figure.dpi": 130})


def rolling(xs, k=10):
    out = []
    for i in range(len(xs)):
        w = xs[max(0, i - k + 1):i + 1]
        out.append(sum(w) / len(w))
    return out


def reward_curve(run="runs/grpo", out="figures/reward_curve.png", check_w=0.2, title="GRPO run 1 (reward v1)"):
    hist = [h for h in json.load(open(f"{run}/log_history.json")) if "reward" in h]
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
        ax.plot(steps, rolling([v / check_w for v in ck]), color=ORANGE, lw=2, label="Share passing the static checker")
    kr = [(h["step"], h["mutant_kill_rate"]) for h in hist if h.get("mutant_kill_rate") is not None]
    if kr:
        ax.plot([k for k, _ in kr], rolling([v for _, v in kr]), color=PURPLE, lw=2, label="Mutant kill rate of own contracts")
    wr = [(h["step"], h["wrong_output_rejection"]) for h in hist if h.get("wrong_output_rejection") is not None]
    if wr:
        ax.plot([k for k, _ in wr], rolling([v for _, v in wr]), color=TEAL, lw=2,
                label="Silent wrong outputs rejected by own contracts")
    oc = [(h["step"], h["own_contracts_per_program"]) for h in hist if h.get("own_contracts_per_program") is not None]
    if oc:
        ax.plot([k for k, _ in oc], rolling([min(v, 1.0) for _, v in oc]), color=GRAY, lw=1.5, ls="--",
                label="Own contracts per program (capped at 1)")
    # drawn after the dashed line: the two nearly coincide in run 3 (almost every own clause mentions `result`)
    rc = [(h["step"], h["result_clause_share"]) for h in hist if h.get("result_clause_share") is not None]
    if rc:
        ax.plot([k for k, _ in rc], rolling([v for _, v in rc]), color=LIGHTTEAL, lw=3, alpha=0.8, zorder=1,
                label="Programs with a clause on `result`")
    ax.set_xlabel("GRPO step (32 completions per step)")
    ax.set_ylim(0, 1.02)
    ax.set_title(f"{title}: Veri training tasks (rolling mean over 10 steps)", fontsize=10, color=INK, loc="left")
    if kr or wr:  # many series: keep the legend off the curves
        fig.set_size_inches(7.5, 5.4)
        ax.legend(frameon=False, fontsize=8.5, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.14))
    else:
        ax.legend(frameon=False, loc="lower right", fontsize=8.5)
    fig.tight_layout()
    fig.savefig(out)


def get(tag, lang, split):
    p = f"results/{tag}_{lang}_{split}.json"
    return json.load(open(p)) if os.path.exists(p) else None


# evaluation tag of the model run 3 starts from, with prompt v3 (base_p3 or rl_p3); set by the launcher
RUN3_START = (open("runs/grpo_v3/start_tag.txt").read().strip() if os.path.exists("runs/grpo_v3/start_tag.txt")
              else os.environ.get("RUN3_START", "base_p3"))


def pass_at_1():
    rows = [("Veri\nprompt v1\nbefore RL", get("base", "veri", "test"), BLUE),
            ("Veri\nafter RL 1\n(reward v1)", get("rl", "veri", "test"), GREEN),
            ("Veri\nprompt v2\nbefore RL", get("base_p2", "veri", "test"), LIGHTBLUE),
            ("Veri\nafter RL 2\n(reward v2)", get("rl2", "veri", "test"), PURPLE),
            ("Veri\nprompt v3\nbefore RL 3", get(RUN3_START, "veri", "test"), LIGHTTEAL),
            ("Veri\nafter RL 3\n(reward v3)", get("rl3", "veri", "test"), TEAL),
            ("Python\n(same model)", get("base", "py", "test"), GRAY)]
    rows = [r for r in rows if r[1]]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.4), sharey=True)
    for ax, mode, title in ((axes[0], "greedy", "greedy pass@1"), (axes[1], "sampled", "sampled pass@1 (T=0.8, n=8)")):
        vals = [r[1][mode]["pass@1"] * 100 for r in rows]
        bars = ax.bar(range(len(rows)), vals, color=[r[2] for r in rows], width=0.62)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 1.5, f"{v:.0f}%", ha="center", color=INK, fontsize=9.5)
        ax.set_xticks(range(len(rows)), [r[0] for r in rows], fontsize=7.5)
        ax.set_title(title, fontsize=10, color=INK, loc="left")
        ax.set_ylim(0, 112)
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("Test tasks solved (%)")
    n = rows[0][1]["n_tasks"]
    fig.suptitle(f"pass@1 on the {n} test tasks (never seen in training)", fontsize=10, color=INK, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig("figures/pass_at_1.png")


def contracts():
    b = json.load(open("results/bug_analysis.json"))
    rows = [("prompt v1\nbefore RL", "base_veri_test", BLUE), ("after RL 1\n(reward v1)", "rl_veri_test", GREEN),
            ("prompt v2\nbefore RL", "base_p2_veri_test", LIGHTBLUE), ("after RL 2\n(reward v2)", "rl2_veri_test", PURPLE),
            ("prompt v3\nbefore RL 3", f"{RUN3_START}_veri_test", LIGHTTEAL), ("after RL 3\n(reward v3)", "rl3_veri_test", TEAL)]
    rows = [r for r in rows if r[1] in b and "contract_quality" in b[r[1]]]
    metrics = [("share_with_own_contracts", "Programs with\nown contracts"),
               ("sound_share_of_those", "...of which sound\n(no false alarm)"),
               ("mutant_kill_rate", "Mutants caught\nby own contracts"),
               ("wrong_output_rejection", "Silent wrong outputs\nrejected (reward v3)"),
               ("flagged_share", "Genuine bugs flagged\nby an error")]
    fig, ax = plt.subplots(figsize=(12, 4.6))
    w = 0.8 / len(rows)
    for i, (label, tag, color) in enumerate(rows):
        q = dict(b[tag]["contract_quality"]["sampled"])
        q["flagged_share"] = b[tag]["genuine_bug_detection"]["flagged_share"] or 0
        vals = [q.get(m, 0) * 100 for m, _ in metrics]
        xs = [j + (i - (len(rows) - 1) / 2) * w for j in range(len(metrics))]
        bars = ax.bar(xs, vals, width=w, color=color, label=label.replace("\n", " "))
        for x, v in zip(xs, vals):
            ax.text(x, v + 1.2, f"{v:.0f}", ha="center", fontsize=8, color=INK)
    py = b.get("base_py_test", {}).get("failing_runs")
    if py:
        ax.plot([len(metrics) - 1.45, len(metrics) - 0.55], [100 * py["flagged"] / py["failing_test_runs"]] * 2,
                color=GRAY, lw=2, ls="--", label="Python (bugs flagged)")
    ax.set_xticks(range(len(metrics)), [m[1] for m in metrics], fontsize=9)
    ax.set_ylabel("%")
    ax.set_ylim(0, 112)
    ax.grid(axis="x", visible=False)
    ax.legend(frameon=False, fontsize=8.5, ncol=5, loc="upper center", bbox_to_anchor=(0.5, -0.16))
    ax.set_title("Contracts written by the model, test tasks (sampled programs, T=0.8)", fontsize=10, color=INK, loc="left")
    fig.tight_layout()
    fig.savefig("figures/contracts.png")


def vram_time(run="runs/grpo", out="figures/vram_time.png", title="GRPO run 1"):
    steps = [json.loads(l) for l in open(f"{run}/steps.jsonl")]
    fig, ax = plt.subplots(figsize=(7.5, 3.4))
    ax.plot([s["step"] for s in steps], [s["step_s"] for s in steps], color=BLUE, lw=1.2)
    ax.set_xlabel("GRPO step")
    ax.set_ylabel("Step duration (s)")
    ax2 = ax.twinx()
    ax2.plot([s["step"] for s in steps], [s["max_reserved_gb"] for s in steps], color=ORANGE, lw=1.5)
    ax2.set_ylabel("Peak VRAM reserved by PyTorch (GB)", color=ORANGE)
    ax2.grid(False)
    ax2.set_ylim(0, 16.5)
    ax.set_title(f"{title}: training cost on the RTX 5080 (16 GB)", fontsize=10, color=INK, loc="left")
    fig.tight_layout()
    fig.savefig(out)


if __name__ == "__main__":
    jobs = [("pass_at_1", pass_at_1), ("contracts", contracts), ("reward_curve", reward_curve), ("vram_time", vram_time),
            ("reward_curve_v2", lambda: reward_curve("runs/grpo_v2", "figures/reward_curve_v2.png", 0.1, "GRPO run 2 (reward v2)")),
            ("vram_time_v2", lambda: vram_time("runs/grpo_v2", "figures/vram_time_v2.png", "GRPO run 2")),
            ("reward_curve_v3", lambda: reward_curve("runs/grpo_v3", "figures/reward_curve_v3.png", 0.1, "GRPO run 3 (reward v3)")),
            ("vram_time_v3", lambda: vram_time("runs/grpo_v3", "figures/vram_time_v3.png", "GRPO run 3"))]
    for name, f in jobs:
        try:
            f()
            print("ok", name)
        except (FileNotFoundError, KeyError) as e:
            print("missing", name, e)
