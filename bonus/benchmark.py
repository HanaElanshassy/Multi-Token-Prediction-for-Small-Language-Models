"""Benchmark: normal greedy decoding vs speculative decoding (bonus task).

    python -m bonus.benchmark --target gpt2-large --draft distilbert/distilgpt2 \
        --out results/bonus/gpt2-large

Same target model, same hardware, same prompts, same decoding settings (greedy,
batch 1, same number of new tokens, FP16 on GPU) for every method:
    baseline      target alone, KV cache, one token per forward pass (our loop)
    hf_generate   target alone with Hugging Face model.generate (reference only)
    spec_g<k>     speculative decoding with draft length gamma = k

Prompts: the first `prompt_len` tokens of evenly spaced 128-token blocks of the
WikiText-2 TEST split (same blocks as the main project). Methods run one after
the other on each prompt, so they see the same GPU conditions.

Writes to --out:
    per_prompt.csv   one row per (prompt, method): time, tokens, acceptance, match
    summary.json / summary.md   totals per method: latency, tokens/s, speedup,
                     peak memory, acceptance rate, tokens per target call, output match
    fig_speedup.png  speedup and acceptance rate for each gamma
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import statistics as st
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from bonus.speculative import greedy_generate, speculative_generate  # noqa: E402


def load_prompts(n, prompt_len, cfg_path="configs/base.yaml"):
    from data import build_datasets
    from utils import load_config

    cfg = load_config(cfg_path)
    lm, tok = build_datasets(cfg)
    test = lm["test"]["input_ids"]
    step = max(len(test) // n, 1)
    prompts = [test[i * step][:prompt_len].unsqueeze(0) for i in range(n)]
    return prompts, tok


def peak_reset(device):
    if device.type == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()


def peak_mb(device):
    if device.type == "cuda":
        torch.cuda.synchronize()
        return torch.cuda.max_memory_allocated() / 2**20
    return None


def first_mismatch(a, b):
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i
    return None if len(a) == len(b) else min(len(a), len(b))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", default="gpt2-large")
    ap.add_argument("--draft", default="distilbert/distilgpt2")
    ap.add_argument("--gammas", type=int, nargs="+", default=[1, 2, 3, 4, 5, 6, 8])
    ap.add_argument("--n_prompts", type=int, default=50)
    ap.add_argument("--prompt_len", type=int, default=64)
    ap.add_argument("--max_new_tokens", type=int, default=128)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--fp32", action="store_true", help="disable FP16 on GPU")
    ap.add_argument("--out", default="results/bonus/gpt2-large")
    ap.add_argument("--show", type=int, default=2, help="print the text of the first N prompts")
    args = ap.parse_args()

    from transformers import AutoModelForCausalLM

    torch.manual_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.float16 if (device.type == "cuda" and not args.fp32) else torch.float32
    os.makedirs(args.out, exist_ok=True)

    prompts, tok = load_prompts(args.n_prompts + args.warmup, args.prompt_len)
    warm, prompts = prompts[: args.warmup], prompts[args.warmup:]

    peak_reset(device)
    target = AutoModelForCausalLM.from_pretrained(args.target, torch_dtype=dtype).to(device).eval()
    target_mb = peak_mb(device)
    draft = AutoModelForCausalLM.from_pretrained(args.draft, torch_dtype=dtype).to(device).eval()
    both_mb = peak_mb(device)
    n_t = sum(p.numel() for p in target.parameters()) / 1e6
    n_d = sum(p.numel() for p in draft.parameters()) / 1e6
    print(f"target {args.target} ({n_t:.0f}M), draft {args.draft} ({n_d:.0f}M), {device}, {dtype}")

    eos = tok.eos_token_id
    N = args.max_new_tokens

    def run(method, p):
        if method == "baseline":
            return greedy_generate(target, p, N, eos)
        if method == "hf_generate":
            import time

            peak_reset(device)
            t0 = time.perf_counter()
            with torch.no_grad():
                out = target.generate(p, max_new_tokens=N, do_sample=False, num_beams=1,
                                      pad_token_id=eos, eos_token_id=eos)
            if device.type == "cuda":
                torch.cuda.synchronize()
            from bonus.speculative import GenStats

            stt = GenStats(time_s=time.perf_counter() - t0)
            new = out[0, p.size(1):].tolist()
            stt.new_tokens = len(new)
            return new, stt
        g = int(method.split("_g")[1])
        return speculative_generate(target, draft, p, N, gamma=g, eos_token_id=eos)

    methods = ["baseline", "hf_generate"] + [f"spec_g{g}" for g in args.gammas]

    # ---- warm-up (CUDA kernels, allocator), not counted
    for p in warm:
        for m in methods:
            run(m, p.to(device))

    rows = []
    peaks = {m: 0.0 for m in methods}
    for i, p in enumerate(prompts):
        p = p.to(device)
        base_out = None
        for m in methods:
            peak_reset(device)
            out, s = run(m, p)
            pk = peak_mb(device)
            if pk is not None:
                peaks[m] = max(peaks[m], pk)
            if m == "baseline":
                base_out = out
            mm = first_mismatch(out, base_out)
            rows.append({
                "prompt": i, "method": m, "time_s": s.time_s, "new_tokens": s.new_tokens,
                "tokens_per_s": s.tokens_per_s, "target_calls": s.target_calls,
                "draft_calls": s.draft_calls, "proposed": s.proposed, "accepted": s.accepted,
                "same_as_baseline": out == base_out,
                "first_mismatch": "" if mm is None else mm,
            })
            if i < args.show:
                print(f"\n[{m}] {tok.decode(out)[:300]!r}")
        if i < args.show:
            print("\nPROMPT:", repr(tok.decode(p[0])))
        print(f"prompt {i + 1}/{len(prompts)} done")

    with open(os.path.join(args.out, "per_prompt.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    # ---- summary per method
    base_rows = [r for r in rows if r["method"] == "baseline"]
    base_time = sum(r["time_s"] for r in base_rows)
    base_by_prompt = {r["prompt"]: r["time_s"] for r in base_rows}
    summary = {"target": args.target, "draft": args.draft, "target_params_M": n_t,
               "draft_params_M": n_d, "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
               "dtype": str(dtype), "n_prompts": len(prompts), "prompt_len": args.prompt_len,
               "max_new_tokens": N, "weights_MB_target": target_mb, "weights_MB_target_plus_draft": both_mb,
               "methods": {}}
    for m in methods:
        rs = [r for r in rows if r["method"] == m]
        tot_t = sum(r["time_s"] for r in rs)
        tot_n = sum(r["new_tokens"] for r in rs)
        ratios = [base_by_prompt[r["prompt"]] / r["time_s"] for r in rs]
        prop = sum(r["proposed"] for r in rs)
        summary["methods"][m] = {
            "latency_s_mean": st.mean(r["time_s"] for r in rs),
            "latency_s_std": st.stdev(r["time_s"] for r in rs) if len(rs) > 1 else 0.0,
            "ms_per_token": 1000 * tot_t / tot_n,
            "tokens_per_s": tot_n / tot_t,
            "speedup_total": base_time / tot_t,
            "speedup_per_prompt_mean": st.mean(ratios),
            "speedup_per_prompt_min": min(ratios),
            "speedup_per_prompt_max": max(ratios),
            "peak_mem_MB": peaks[m] if device.type == "cuda" else None,
            "acceptance_rate": (sum(r["accepted"] for r in rs) / prop) if prop else None,
            "tokens_per_target_call": tot_n / max(sum(r["target_calls"] for r in rs), 1)
            if m != "hf_generate" else None,
            "outputs_identical_to_baseline": sum(r["same_as_baseline"] for r in rs),
        }
    with open(os.path.join(args.out, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    lines = [
        f"Target `{args.target}` ({n_t:.0f}M), draft `{args.draft}` ({n_d:.0f}M), {summary['device']}, "
        f"{dtype}, greedy, batch 1, {len(prompts)} WikiText-2 test prompts of {args.prompt_len} tokens, "
        f"{N} new tokens each.",
        "Speedup = total baseline time / total method time. Identical = outputs equal to the baseline, token for token.",
        "",
        "| Method | Latency per prompt (s) | ms / token | Tokens/s | Speedup | Speedup range (per prompt) "
        "| Peak mem (MB) | Acceptance rate | Tokens per target call | Identical |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    def opt(x, f):
        return "-" if x is None else f(x)

    for m in methods:
        s = summary["methods"][m]
        lines.append(" | ".join([
            f"| {m}",
            f"{s['latency_s_mean']:.3f} ± {s['latency_s_std']:.3f}",
            f"{s['ms_per_token']:.2f}",
            f"{s['tokens_per_s']:.1f}",
            f"{s['speedup_total']:.2f}x",
            f"{s['speedup_per_prompt_min']:.2f}–{s['speedup_per_prompt_max']:.2f}x",
            opt(s["peak_mem_MB"], lambda x: f"{x:.0f}"),
            opt(s["acceptance_rate"], lambda x: f"{100 * x:.1f}%"),
            opt(s["tokens_per_target_call"], lambda x: f"{x:.2f}"),
            f"{s['outputs_identical_to_baseline']}/{len(prompts)} |",
        ]))
    table = "\n".join(lines)
    with open(os.path.join(args.out, "summary.md"), "w") as f:
        f.write(table + "\n")
    print("\n" + table)

    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        gs = args.gammas
        sp = [summary["methods"][f"spec_g{g}"]["speedup_total"] for g in gs]
        ar = [100 * summary["methods"][f"spec_g{g}"]["acceptance_rate"] for g in gs]
        fig, axes = plt.subplots(1, 2, figsize=(9, 3.2))
        axes[0].plot(gs, sp, "o-", color="#257de0", lw=2, ms=8)
        axes[0].axhline(1.0, color="#666666", lw=1, ls="--")
        axes[0].text(gs[-1], 1.0, " baseline", va="bottom", ha="right", color="#666666", fontsize=8)
        axes[0].set(xlabel="draft length gamma", ylabel="speedup vs baseline (x)", title="Speedup")
        axes[1].plot(gs, ar, "o-", color="#f47230", lw=2, ms=8)
        axes[1].set(xlabel="draft length gamma", ylabel="accepted draft tokens (%)", title="Acceptance rate")
        for a in axes:
            a.grid(alpha=0.3)
            a.spines[["top", "right"]].set_visible(False)
        fig.suptitle(f"{args.target} with {args.draft} as draft", fontsize=10)
        fig.tight_layout()
        fig.savefig(os.path.join(args.out, "fig_speedup.png"), dpi=200)
        print("saved", os.path.join(args.out, "fig_speedup.png"))
    except ImportError:
        pass


if __name__ == "__main__":
    main()
