"""
Part 15: reinforcement learning with verifiable rewards. GRPO (llm/grpo.py) on Qwen3-0.6B (my code, step 12)
+ LoRA, on two-step arithmetic word problems that Python can check. No human labels, no reward model:
the reward is 1 if the number after the last 'Answer:' is right, else 0.

    before: greedy accuracy on 30 held-out problems
    train : each step, 2 problems x 4 sampled answers -> rewards -> group advantages -> one LoRA update
    after : greedy accuracy on the same 30 held-out problems

Run:  python steps/20_grpo/grpo_train.py              (--steps 20 --lr 5e-5)
Needs models/qwen3_0.6B (step 12).
Log:  logs/grpo_train.txt  (+ grpo_train.json, grpo_train.png); saves models/qwen3_grpo_lora.pth
RAM:  ~4-5 GB. Time: ~25-30 min on a laptop CPU.
"""
import argparse
import json
import random
import re
import sys
import time
from pathlib import Path

import torch
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from llm.grpo import completion_logprobs, group_advantages, sample_group
from llm.lora import add_lora, count_params, freeze, lora_state_dict
from llm.memwatch import PeakRAM, free_ram_gb
from llm.paths import MODELS_DIR
from llm.qwen3 import generate, load_qwen3
from llm.runlog import RunLog

DIR = MODELS_DIR / "qwen3_0.6B"
OUT = MODELS_DIR / "qwen3_grpo_lora.pth"
NAMES = ["Ravi", "Priya", "Aman", "Neha", "Kabir", "Sara", "Arjun", "Meera"]
ITEMS = ["apples", "pencils", "stickers", "marbles", "books", "coins"]


def make_problem(rng):
    a, b, c, d = rng.randint(20, 99), rng.randint(3, 9), rng.randint(12, 49), rng.randint(5, 40)
    name, item = rng.choice(NAMES), rng.choice(ITEMS)
    kind = rng.randint(0, 2)
    if kind == 0:
        text = f"{name} has {a} {item}. {name} buys {b} packs with {c} {item} in each pack, then gives away {d}. How many {item} does {name} have now?"
        ans = a + b * c - d
    elif kind == 1:
        text = f"A shop had {a * b} {item}. It sold them equally to {b} schools, and each school then got {d} more. How many {item} does each school have?"
        ans = a + d
    else:
        text = f"{name} reads {c} pages a day for {b} days, and then {a} pages on the last day. How many pages in total?"
        ans = b * c + a
    return text, ans


def prompt(text):
    return (f"<|im_start|>user\n{text}\nThink briefly, then end with a line 'Answer: <number>'.<|im_end|>\n"
            f"<|im_start|>assistant\n<think>\n\n</think>\n\n")


def reward(text, truth):
    found = re.findall(r"Answer:\s*\**\s*(-?[\d,]+)", text)
    if not found:
        return 0.0
    try:
        return 1.0 if int(found[-1].replace(",", "")) == truth else 0.0
    except ValueError:
        return 0.0


def evaluate(model, tok, eos, problems, max_new):
    model.eval()
    right, formatted, lengths, samples = 0, 0, [], []
    for text, truth in problems:
        out, _ = generate(model, torch.tensor([tok.encode(prompt(text)).ids]), max_new, eos_ids=eos)
        ans = tok.decode(out)
        right += reward(ans, truth)
        formatted += bool(re.search(r"Answer:\s*\**\s*-?[\d,]+", ans))
        lengths.append(len(out))
        samples.append(ans.strip())
    n = len(problems)
    return {"accuracy": right / n, "formatted": formatted / n, "mean_tokens": sum(lengths) / n, "samples": samples}


def plot(hist, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    s = [h["step"] for h in hist]
    fig, ax = plt.subplots(figsize=(8, 4), dpi=130)
    ax.plot(s, [h["mean_reward"] for h in hist], marker="o", ms=3, label="mean reward of sampled answers")
    w = 5
    smooth = [sum(h["mean_reward"] for h in hist[max(0, i - w + 1):i + 1]) / len(hist[max(0, i - w + 1):i + 1])
              for i in range(len(hist))]
    ax.plot(s, smooth, lw=2, label=f"{w}-step average")
    ax.set_xlabel("GRPO step")
    ax.set_ylabel("reward (fraction correct)")
    ax.set_ylim(-0.05, 1.05)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path)


def main(args):
    free = free_ram_gb()
    print(f"free RAM before start: {free:.1f} GB")
    if free < 5:
        sys.exit("need at least 5 GB free RAM: close other apps and run again")
    rng = random.Random(123)
    train = [make_problem(rng) for _ in range(args.steps * args.prompts)]
    test = [make_problem(random.Random(999 + i)) for i in range(30)]
    print(f"example: {train[0][0]}  ->  {train[0][1]}")

    tok = Tokenizer.from_file(str(DIR / "tokenizer.json"))
    eos = {tok.token_to_id("<|im_end|>"), tok.token_to_id("<|endoftext|>")}
    gen = torch.Generator().manual_seed(123)

    with PeakRAM() as ram:
        model, _, _ = load_qwen3(DIR)
        freeze(model)
        torch.manual_seed(123)
        add_lora(model.layers, rank=args.rank, alpha=args.alpha)          # every Linear inside the 28 blocks
        total, trainable = count_params(model)
        print(f"Qwen3-0.6B + LoRA r={args.rank} alpha={args.alpha} in all 28 blocks: trainable {trainable:,} "
              f"({trainable / total:.2%})  |  G={args.group} samples per problem, {args.prompts} problems per step, "
              f"{args.steps} steps, lr {args.lr}, temperature 0.8, max {args.max_new} new tokens, no KL term")

        t0 = time.time()
        before = evaluate(model, tok, eos, test, args.max_new)
        print(f"BEFORE: greedy accuracy {before['accuracy']:.0%} on {len(test)} held-out problems  |  "
              f"'Answer: N' format {before['formatted']:.0%}  |  {before['mean_tokens']:.0f} tokens per answer  "
              f"({(time.time() - t0) / 60:.1f} min)")

        opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=0.0)
        hist, start = [], time.time()
        for step in range(1, args.steps + 1):
            batch = train[(step - 1) * args.prompts: step * args.prompts]
            rewards_all, groups_used, lens = [], 0, []
            opt.zero_grad()
            for text, truth in batch:
                p_ids = tok.encode(prompt(text)).ids
                model.eval()
                outs = sample_group(model, p_ids, args.group, args.max_new, eos, generator=gen)
                rs = [reward(tok.decode(o), truth) for o in outs]
                rewards_all += rs
                lens += [len(o) for o in outs]
                adv = group_advantages(rs)
                if float(adv.abs().sum()) == 0:                           # all equal: no learning signal here
                    continue
                groups_used += 1
                model.train()
                lp = completion_logprobs(model, p_ids, outs, pad_id=next(iter(eos)))
                loss = -(adv * lp).mean() / len(batch)
                loss.backward()
            if groups_used:
                opt.step()
            mr = sum(rewards_all) / len(rewards_all)
            hist.append({"step": step, "mean_reward": mr, "groups_with_signal": groups_used,
                         "mean_len": sum(lens) / len(lens)})
            print(f"step {step:2}/{args.steps}: reward {mr:.2f} ({int(sum(rewards_all))}/{len(rewards_all)} sampled answers right)"
                  f"  |  problems with a learning signal {groups_used}/{len(batch)}  |  {sum(lens) / len(lens):.0f} tokens  "
                  f"({(time.time() - start) / 60:.1f} min)", flush=True)
        minutes = (time.time() - start) / 60

        after = evaluate(model, tok, eos, test, args.max_new)
    print(f"\nAFTER : greedy accuracy {after['accuracy']:.0%} on the same {len(test)} problems  |  "
          f"'Answer: N' format {after['formatted']:.0%}  |  {after['mean_tokens']:.0f} tokens per answer")
    print(f"BEFORE: greedy accuracy {before['accuracy']:.0%}  |  format {before['formatted']:.0%}  |  "
          f"{before['mean_tokens']:.0f} tokens")
    changed = sum(b != a for b, a in zip(before["samples"], after["samples"]))
    print(f"answers that changed: {changed} / {len(test)}  |  training {minutes:.1f} min  |  peak RAM {ram.peak_gb:.2f} GB")
    for (text, truth), b, a in list(zip(test, before["samples"], after["samples"]))[:2]:
        print(f"\n{text}  (answer {truth})\n  before: {b[:200]!r}\n  after : {a[:200]!r}")

    torch.save(lora_state_dict(model), OUT)
    plot(hist, ROOT / "logs" / "grpo_train.png")
    (ROOT / "logs" / "grpo_train.json").write_text(json.dumps({
        "args": vars(args), "trainable": trainable, "minutes": minutes, "peak_ram_gb": ram.peak_gb,
        "before": before, "after": after, "history": hist, "test": test}, indent=1, ensure_ascii=False),
        encoding="utf-8")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, default=20)
    p.add_argument("--prompts", type=int, default=2)
    p.add_argument("--group", type=int, default=4)
    p.add_argument("--lr", type=float, default=5e-5)
    p.add_argument("--rank", type=int, default=16)
    p.add_argument("--alpha", type=float, default=1.0)
    p.add_argument("--max_new", type=int, default=96)
    a = p.parse_args()
    with RunLog("grpo_train"):
        main(a)
