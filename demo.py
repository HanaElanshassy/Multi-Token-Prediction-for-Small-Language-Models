"""Live demo: the three models side by side on the same prompt.

    python demo.py                                   # default prompts, seed-42 models
    python demo.py --prompt "The history of Egypt"   # your own prompt
    python demo.py --interactive                     # type prompts until empty line

Needs the models saved by the notebook (train.py --save_model), by default
results/phase2/{base,mtp,improved}_s42/model. All three generate with head 1 only
(the normal next-token head), greedy decoding, same prompt and same max length,
so any difference in the text comes from training, not from decoding settings.
Prints the summary table first (results/phase2/summary.md) if it exists.
"""
from __future__ import annotations

import argparse
import os
import time

import torch
import torch.nn.functional as F

MODELS = [("Base NTP", "base"), ("Standard MTP", "mtp"), ("Improved MTP", "improved")]
PROMPTS = [
    "The game was released in Japan in",
    "The river flows through the city of",
    "In 1914, the British army",
]


def load(path, device):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(path)
    model = AutoModelForCausalLM.from_pretrained(path).to(device).eval()
    return model, tok


@torch.no_grad()
def generate(model, tok, prompt, max_new_tokens, device):
    ids = tok(prompt, return_tensors="pt").input_ids.to(device)
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.time()
    out = model.generate(ids, max_new_tokens=max_new_tokens, do_sample=False,
                         pad_token_id=tok.eos_token_id)
    if device.type == "cuda":
        torch.cuda.synchronize()
    dt = time.time() - t0
    new = out[0, ids.size(1):]
    # NLL of the model's own continuation under itself is not informative, so we
    # report the perplexity of the PROMPT (how surprised the model is by real text)
    logits = model(ids).logits[0, :-1]
    ppl = torch.exp(F.cross_entropy(logits.float(), ids[0, 1:])).item() if ids.size(1) > 1 else float("nan")
    return tok.decode(new, skip_special_tokens=True), len(new) / dt, ppl


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="results/phase2")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--prompt", action="append", default=None)
    ap.add_argument("--max_new_tokens", type=int, default=40)
    ap.add_argument("--interactive", action="store_true")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    summary = os.path.join(args.root, "summary.md")
    if os.path.exists(summary):
        print(open(summary).read())

    models = []
    for name, key in MODELS:
        path = os.path.join(args.root, f"{key}_s{args.seed}", "model")
        if not os.path.isdir(path):
            print(f"[skip] {name}: no saved model in {path}")
            continue
        models.append((name, *load(path, device)))
    if not models:
        raise SystemExit("no saved models found; run the notebook with SAVE_MODELS = True")

    def show(prompt):
        print("=" * 100)
        print(f"PROMPT: {prompt!r}")
        for name, model, tok in models:
            text, tps, ppl = generate(model, tok, prompt, args.max_new_tokens, device)
            print(f"\n[{name}]  prompt PPL {ppl:.1f} | {tps:.0f} tokens/s")
            print("   " + text.replace("\n", " "))
        print()

    prompts = args.prompt or PROMPTS
    for p in prompts:
        show(p)
    if args.interactive:
        while True:
            p = input("prompt (empty to quit)> ").strip()
            if not p:
                break
            show(p)


if __name__ == "__main__":
    main()
