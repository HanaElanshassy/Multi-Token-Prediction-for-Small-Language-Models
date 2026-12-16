"""Phase 2 summary: Base NTP vs Standard MTP vs Improved MTP (+ ablations), over seeds.

    python summarize.py --root results/phase2

Expects one folder per run named <variant>_s<seed>, e.g. results/phase2/improved_s43,
each holding the metrics.json / train_log.jsonl written by train.py.

Writes to <root>/:
    per_seed.csv        one row per run (raw numbers, nothing averaged)
    summary.csv / .md   mean and sample std over seeds per variant, gap recovery R,
                        paired differences vs Standard MTP
    fig_test_ppl.png    head-1 test perplexity per variant (each seed, mean, std)
    fig_weights.png     learned head weights during training (Improved MTP, A2)
    fig_train_ce.png    training CE of head 1 and head 2 (mean over seeds)
    fig_tradeoff.png    head-1 test PPL vs head-2 acceptance rate, one dot per run
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import re
import statistics as st

from utils import load_json

# fixed order and fixed colour per variant (same in every figure)
VARIANTS = [
    ("base", "Base NTP", "#257de0"),
    ("mtp", "Standard MTP", "#f47230"),
    ("improved", "Improved MTP", "#00b894"),
    ("a1_fixed_learned", "A1: fixed at learned values", "#f2a600"),
    ("ablation_norm", "A2: normalised learned weights", "#ee7fac"),
    ("a3_fixed_08_02", "A3: fixed 0.8/0.2", "#008a17"),
    ("a4_lr1e-3", "A4: s learning rate 1e-3", "#6a4ce2"),
]
LABEL = {k: l for k, l, _ in VARIANTS}
COLOR = {k: c for k, _, c in VARIANTS}

METRICS = [  # (column, how to read it from metrics.json)
    ("val_loss", lambda m: m["final_val"]["loss"]),
    ("val_ppl", lambda m: m["final_val"]["perplexity"]),
    ("val_top1", lambda m: m["final_val"]["top1_acc"]),
    ("test_loss", lambda m: m["final_test"]["loss"]),
    ("test_ppl", lambda m: m["final_test"]["perplexity"]),
    ("test_top1", lambda m: m["final_test"]["top1_acc"]),
    ("head2_test_top1", lambda m: m["final_test"].get("head2_top1_acc")),
    ("head2_accept_rate", lambda m: m["final_test"].get("head2_accept_rate")),
    ("train_time_min", lambda m: m["train_time_s"] / 60),
    ("peak_mem_MB", lambda m: m.get("peak_gpu_mem_allocated_MB")),
    ("params_M", lambda m: m["params"]["total"] / 1e6),
    ("w1", lambda m: (m.get("final_head_weights") or [None, None])[0]),
    ("w2", lambda m: (m.get("final_head_weights") or [None, None])[1]),
]


def load_log(run_dir):
    with open(os.path.join(run_dir, "train_log.jsonl")) as f:
        return [json.loads(l) for l in f if l.strip()]


def find_runs(root):
    runs = {}
    for d in sorted(glob.glob(os.path.join(root, "*_s*"))):
        m = re.fullmatch(r"(.+)_s(\d+)", os.path.basename(d))
        if m and os.path.exists(os.path.join(d, "metrics.json")):
            runs.setdefault(m.group(1), {})[int(m.group(2))] = d
    return runs


def mean_std(xs):
    xs = [x for x in xs if x is not None]
    if not xs:
        return None, None
    return st.mean(xs), (st.stdev(xs) if len(xs) > 1 else 0.0)


def fmt(x, col, std=False):
    if x is None:
        return "-"
    if "top1" in col or "accept" in col:
        return f"{100 * x:.2f}"
    if col in ("w1", "w2"):
        return f"{x:.3f}"
    if "loss" in col:
        return f"{x:.4f}"
    if col == "peak_mem_MB":
        return f"{x:.0f}"
    return f"{x:.2f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="results/phase2")
    args = ap.parse_args()

    runs = find_runs(args.root)
    order = [k for k, _, _ in VARIANTS if k in runs] + sorted(k for k in runs if k not in LABEL)
    if not order:
        raise SystemExit(f"no runs found in {args.root}")
    vals = {v: {s: {c: f(load_json(os.path.join(d, "metrics.json"))) for c, f in METRICS}
                for s, d in runs[v].items()} for v in order}

    # ---------------------------------------------------------------- per seed (raw)
    cols = [c for c, _ in METRICS]
    with open(os.path.join(args.root, "per_seed.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["variant", "seed"] + cols)
        for v in order:
            for s in sorted(vals[v]):
                w.writerow([v, s] + [vals[v][s][c] for c in cols])

    # ---------------------------------------------------------------- mean +- std
    summary = {}
    for v in order:
        summary[v] = {c: mean_std([vals[v][s][c] for s in vals[v]]) for c in cols}
        summary[v]["seeds"] = sorted(vals[v])

    # gap recovery R = (PPL_mtp - PPL_x) / (PPL_mtp - PPL_base), per seed then averaged
    def gap_r(v):
        if "base" not in vals or "mtp" not in vals:
            return None, None
        rs = []
        for s in vals[v]:
            if s in vals["base"] and s in vals["mtp"]:
                pb, pm, px = (vals[k][s]["test_ppl"] for k in ("base", "mtp", v))
                if pm != pb:
                    rs.append((pm - px) / (pm - pb))
        return mean_std(rs)

    # paired difference vs Standard MTP (same seed), test PPL
    def paired(v, col="test_ppl"):
        if "mtp" not in vals:
            return None, None, []
        d = [vals[v][s][col] - vals["mtp"][s][col] for s in vals[v] if s in vals["mtp"]]
        m, sd = mean_std(d)
        return m, sd, d

    with open(os.path.join(args.root, "summary.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["variant", "n_seeds"] + [f"{c}_{x}" for c in cols for x in ("mean", "std")]
                   + ["gap_recovery_mean", "gap_recovery_std", "dppl_vs_mtp_mean", "dppl_vs_mtp_std"])
        for v in order:
            r = gap_r(v)
            p = paired(v)
            w.writerow([v, len(summary[v]["seeds"])]
                       + [x for c in cols for x in summary[v][c]] + list(r) + list(p[:2]))

    def cell(v, c):
        m, sd = summary[v][c]
        if m is None:
            return "-"
        return fmt(m, c) if len(summary[v]["seeds"]) == 1 else f"{fmt(m, c)} ± {fmt(sd, c)}"

    lines = [
        "All numbers: mean ± sample std over seeds. Loss / PPL / top-1 use head 1 only.",
        "Top-1 and acceptance rate in %. w1, w2 = final weight of CE1, CE2 seen by the model.",
        "",
        "| Model | Seeds | Val loss | Val PPL | Test loss | Test PPL | Test top-1 | Head-2 top-1 "
        "| Head-2 accept | Train time (min) | Peak mem (MB) | Params (M) | w1 | w2 |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for v in order:
        lines.append("| " + " | ".join(
            [LABEL.get(v, v), ",".join(map(str, summary[v]["seeds"]))]
            + [cell(v, c) for c in ("val_loss", "val_ppl", "test_loss", "test_ppl", "test_top1",
                                    "head2_test_top1", "head2_accept_rate", "train_time_min",
                                    "peak_mem_MB", "params_M", "w1", "w2")]) + " |")
    lines += ["", "Gap recovery R = (PPL_mtp - PPL_x) / (PPL_mtp - PPL_base), test PPL, per seed then "
              "averaged. R = 0: same as Standard MTP, R = 1: same as Base NTP.",
              "Paired difference = test PPL of the variant minus Standard MTP with the same seed "
              "(negative = better).", "",
              "| Model | R | Paired ΔPPL vs Standard MTP | Per-seed ΔPPL |", "|---|---|---|---|"]
    for v in order:
        if v in ("base", "mtp"):
            continue
        rm, rs = gap_r(v)
        pm, ps, pd = paired(v)
        lines.append(f"| {LABEL.get(v, v)} | "
                     + ("-" if rm is None else f"{rm:.2f} ± {rs:.2f}") + " | "
                     + ("-" if pm is None else f"{pm:+.2f} ± {ps:.2f}") + " | "
                     + ", ".join(f"{x:+.2f}" for x in pd) + " |")
    table = "\n".join(lines)
    with open(os.path.join(args.root, "summary.md"), "w") as f:
        f.write(table + "\n")
    print(table)

    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed; skipping figures")
        return
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#666666", "axes.labelcolor": "#191919",
                         "xtick.color": "#666666", "ytick.color": "#666666", "font.size": 9})

    # ---- figure 1: test PPL per variant. Dots = seeds, bar mark = mean, whisker = std.
    # (points, not bars: the axis does not start at 0, and bars would exaggerate gaps)
    short = {"base": "Base\nNTP", "mtp": "Standard\nMTP", "improved": "Improved\nMTP",
             "a1_fixed_learned": "A1 fixed\nat learned", "ablation_norm": "A2\nnormalised",
             "a3_fixed_08_02": "A3 fixed\n0.8/0.2", "a4_lr1e-3": "A4 s LR\n1e-3"}
    fig, ax = plt.subplots(figsize=(6.5, 3.2))
    for i, v in enumerate(order):
        m, sd = summary[v]["test_ppl"]
        c = COLOR.get(v, "#999999")
        ys = [vals[v][s]["test_ppl"] for s in sorted(vals[v])]
        ax.scatter([i] * len(ys), ys, s=28, color=c, alpha=0.6, edgecolor="white", zorder=3)
        ax.errorbar(i + 0.18, m, yerr=sd, fmt="D", ms=7, color=c, ecolor="#191919",
                    capsize=4, lw=1, zorder=4)
        ax.text(i + 0.3, m, f"{m:.2f}", va="center", ha="left", color="#191919", fontsize=8)
    ax.set_xlim(-0.5, len(order) - 0.2)
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels([short.get(v, v) for v in order], fontsize=8)
    ax.set_ylabel("test perplexity, head 1\n(lower is better)")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(args.root, "fig_test_ppl.png"), dpi=200)
    plt.close(fig)

    # ---- figure 2: learned weights during training
    learned = [v for v in order if v in ("improved", "ablation_norm", "a4_lr1e-3")]
    if learned:
        fig, axes = plt.subplots(1, len(learned), figsize=(4 * len(learned), 3), squeeze=False)
        for ax, v in zip(axes[0], learned):
            for s in sorted(runs[v]):
                log = load_log(runs[v][s])
                steps = [r["step"] for r in log]
                for h, ls in ((0, "-"), (1, "--")):
                    ax.plot(steps, [r["head_weights"][h] for r in log], ls, lw=2,
                            color=COLOR.get(v), alpha=0.5 + 0.5 * (s == min(runs[v])),
                            label=f"w{h + 1}" if s == min(runs[v]) else None)
            ax.set(title=LABEL.get(v, v), xlabel="optimizer step", ylabel="weight seen by the model")
            ax.legend(title="solid w1, dashed w2", fontsize=8, title_fontsize=8)
            ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(os.path.join(args.root, "fig_weights.png"), dpi=200)
        plt.close(fig)

    # ---- figure 3: training CE1 / CE2, mean over seeds
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.2))
    for v in order:
        logs = [load_log(runs[v][s]) for s in sorted(runs[v])]
        n = min(len(l) for l in logs)
        steps = [r["step"] for r in logs[0][:n]]
        for ax, key in zip(axes, ("ce1", "ce2")):
            if key in logs[0][0]:
                ys = [st.mean(l[i][key] for l in logs) for i in range(n)]
                ax.plot(steps, ys, lw=2, color=COLOR.get(v, "#999999"), label=LABEL.get(v, v))
    axes[0].set(title="Head 1 (t+1) training CE", xlabel="optimizer step", ylabel="cross-entropy")
    axes[1].set(title="Head 2 (t+2) training CE", xlabel="optimizer step", ylabel="cross-entropy")
    for ax in axes:
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(args.root, "fig_train_ce.png"), dpi=200)
    plt.close(fig)
    # ---- figure 4: trade-off between next-token quality and head-2 usefulness
    mtp_like = [v for v in order if summary[v]["head2_accept_rate"][0] is not None]
    if mtp_like:
        fig, ax = plt.subplots(figsize=(5.5, 3.4))
        for v in mtp_like:
            xs = [vals[v][s]["head2_accept_rate"] * 100 for s in sorted(vals[v])]
            ys = [vals[v][s]["test_ppl"] for s in sorted(vals[v])]
            ax.scatter(xs, ys, s=40, color=COLOR.get(v, "#999999"), edgecolor="white",
                       label=LABEL.get(v, v), zorder=3)
        if "base" in summary:
            ax.axhline(summary["base"]["test_ppl"][0], color="#257de0", ls="--", lw=1)
            ax.text(ax.get_xlim()[1], summary["base"]["test_ppl"][0], "Base NTP (mean) ",
                    ha="right", va="bottom", fontsize=8, color="#191919")
        ax.set(xlabel="head-2 acceptance rate (%), higher = more useful for drafting",
               ylabel="head-1 test PPL (lower is better)")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(os.path.join(args.root, "fig_tradeoff.png"), dpi=200)
        plt.close(fig)
    print("figures saved in", args.root)


if __name__ == "__main__":
    main()
