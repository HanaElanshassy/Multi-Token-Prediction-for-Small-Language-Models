"""Matched comparison: base vs MTP (Phase 1, part E).

    python compare.py --runs results/phase1/base results/phase1/mtp

Writes results/phase1/comparison.md, results/phase1/comparison.csv and results/phase1/loss_curves.png.
"""
from __future__ import annotations

import argparse
import csv
import json
import os

from utils import load_json


def load_log(run_dir):
    with open(os.path.join(run_dir, "train_log.jsonl")) as f:
        return [json.loads(l) for l in f if l.strip()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", default=["results/phase1/base", "results/phase1/mtp"])
    ap.add_argument("--out", default="results/phase1")
    args = ap.parse_args()

    rows = []
    base = load_json(os.path.join(args.runs[0], "metrics.json"))
    if "zero_shot_val" in base:
        z = base["zero_shot_val"]
        rows.append({"model": "distilgpt2 zero-shot (no fine-tuning)",
                     "val_loss": z["loss"], "val_ppl": z["perplexity"], "val_top1": z["top1_acc"],
                     "test_loss": None, "test_ppl": None, "test_top1": None,
                     "train_time_min": None, "peak_mem_MB": None, "params_M": base["params"]["total"] / 1e6})
    for run in args.runs:
        m = load_json(os.path.join(run, "metrics.json"))
        v, t = m["final_val"], m["final_test"]
        rows.append({
            "model": m["run_name"],
            "val_loss": v["loss"], "val_ppl": v["perplexity"], "val_top1": v["top1_acc"],
            "test_loss": t["loss"], "test_ppl": t["perplexity"], "test_top1": t["top1_acc"],
            "train_time_min": m["train_time_s"] / 60,
            "peak_mem_MB": m.get("peak_gpu_mem_allocated_MB"),
            "params_M": m["params"]["total"] / 1e6,
        })

    os.makedirs(args.out, exist_ok=True)
    keys = list(rows[0].keys())
    with open(os.path.join(args.out, "comparison.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)

    def fmt(x, k):
        if x is None:
            return "-"
        if k.endswith("top1"):
            return f"{100 * x:.2f}%"
        return f"{x:.4f}" if "loss" in k else f"{x:.2f}"

    lines = ["| " + " | ".join(keys) + " |", "|" + "---|" * len(keys)]
    for r in rows:
        lines.append("| " + " | ".join(r["model"] if k == "model" else fmt(r[k], k) for k in keys) + " |")
    table = "\n".join(lines)
    with open(os.path.join(args.out, "comparison.md"), "w") as f:
        f.write("Evaluation uses head 1 (next-token) only, for both models.\n\n" + table + "\n")
    print(table)

    try:
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(1, 2, figsize=(11, 4))
        for run in args.runs:
            log = load_log(run)
            name = load_json(os.path.join(run, "metrics.json"))["run_name"]
            steps = [r["step"] for r in log]
            axes[0].plot(steps, [r["ce1"] for r in log], label=f"{name}: CE1 (next token)")
            if "ce2" in log[0]:
                axes[0].plot(steps, [r["ce2"] for r in log], "--", label=f"{name}: CE2 (t+2)")
            vals = load_json(os.path.join(run, "metrics.json"))["val_per_epoch"]
            axes[1].plot([v["epoch"] for v in vals], [v["perplexity"] for v in vals], "o-", label=name)
        axes[0].set(xlabel="optimizer step", ylabel="train cross-entropy", title="Training loss")
        axes[1].set(xlabel="epoch", ylabel="validation perplexity (head 1)", title="Validation PPL")
        for a in axes:
            a.legend()
            a.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(os.path.join(args.out, "loss_curves.png"), dpi=150)
        print("saved", os.path.join(args.out, "loss_curves.png"))
    except ImportError:
        print("matplotlib not installed; skipping plot")


if __name__ == "__main__":
    main()
