"""
My mini GPT (step 5) vs OpenAI's GPT-2 small: same GPTModel class, different weights.

Both models are my GPTModel class. The only difference is the weights:
  mini  = trained by me, 4.27 min, on one 1908 short story (46,080 tokens seen)
  GPT-2 = trained by OpenAI on ~40 GB of web text (WebText)

Tests
  A. Same prompt, greedy: "Every effort moves you"
  B. Prompts from outside the book (does the mini model know anything else?)
  C. Recitation test: give both the first half of line 17 of The Verdict
  D. Loss / perplexity on: Verdict train split, Verdict validation split, and text NEITHER model
     could have seen (the opening of my own Part 1 blog post, written Dec 2026)
  E. Memorisation: longest stretch of each output that appears word for word in The Verdict

Needs models/mini_gpt_verdict_weights.pth (inspect_checkpoint.py) and models/gpt2_124M.pth
(load_openai_gpt2.py).

Run:  python steps/07_pretrained_gpt2/compare_with_gpt2.py
Log:  logs/compare_with_gpt2.txt  (+ compare_with_gpt2.json, compare_with_gpt2_loss.png)
"""
import json
import math
import re
import sys
from difflib import SequenceMatcher
from pathlib import Path

import tiktoken
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from llm.data import create_dataloader_v1
from llm.model import GPTModel, generate_text_simple
from llm.paths import MODELS_DIR, read_verdict
from llm.runlog import RunLog
from llm.training import calc_loss_loader, text_to_token_ids, token_ids_to_text

OUT = ROOT / "logs"
BASE = {"vocab_size": 50257, "emb_dim": 768, "n_heads": 12, "n_layers": 12, "drop_rate": 0.1}
MINI_CFG = {**BASE, "context_length": 256, "qkv_bias": False}
GPT2_CFG = {**BASE, "context_length": 1024, "qkv_bias": True}

# Text neither model can have trained on: the opening of my Part 1 blog post (Dec 2026).
FRESH_TEXT = (
    "For a long time, every LLM I used was an API call. I sent text in, text came back, and I had no "
    "idea what happened in between. I got tired of treating it as a black box. I wanted to see what "
    "actually happens under the hood, and what changes when you turn one number up or down. So I built "
    "a small GPT-2-style model from scratch and trained it on my own laptop."
)
LINE17_PROMPT = "\"Money's only excuse is to put beauty into circulation,\" was one of the axioms"
OTHER_PROMPTS = ["The capital of France is", "Machine learning is", "Once upon a time, there was a"]


def load(cfg, path):
    m = GPTModel(cfg)
    m.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return m.eval()


def greedy(model, tok, prompt, n, ctx):
    with torch.no_grad():
        ids = generate_text_simple(model, text_to_token_ids(prompt, tok), max_new_tokens=n, context_size=ctx)
    return token_ids_to_text(ids, tok)[len(prompt):].replace("\n", " ")


def norm(s):
    return re.sub(r"\s+", " ", s).strip()


def longest_copy(text, book):
    a, b = norm(text), norm(book)
    m = SequenceMatcher(None, a, b, autojunk=False).find_longest_match(0, len(a), 0, len(b))
    return m.size, a[m.a:m.a + m.size]


def text_loss(model, tok, text):
    ids = text_to_token_ids(text, tok)
    with torch.no_grad():
        logits = model(ids[:, :-1])
        return torch.nn.functional.cross_entropy(logits.flatten(0, 1), ids[:, 1:].flatten()).item()


def main():
    tok = tiktoken.get_encoding("gpt2")
    book = read_verdict()
    models = {"mini (mine)": (load(MINI_CFG, MODELS_DIR / "mini_gpt_verdict_weights.pth"), 256),
              "GPT-2 (OpenAI)": (load(GPT2_CFG, MODELS_DIR / "gpt2_124M.pth"), 1024)}
    res = {k: {} for k in models}

    def show(title, prompt, n):
        print(f"\n### {title}\nPrompt: {prompt!r}")
        for name, (m, ctx) in models.items():
            out = greedy(m, tok, prompt, n, ctx)
            size, span = longest_copy(out, book)
            echo = size >= 20 and span.strip() in norm(prompt)
            res[name][title] = {"output": out, "longest_copy_chars": size, "copy_is_prompt_echo": echo}
            print(f"  [{name:<14}] {out.strip()}")
            print(f"  {'':16} longest stretch found in The Verdict: {size} chars"
                  + (f'  -> "{span[:70]}..."' if size >= 30 else "")
                  + ("  (it is the prompt repeated)" if echo else ""))

    show("A. same prompt", "Every effort moves you", 50)
    for i, p in enumerate(OTHER_PROMPTS, 1):
        show(f"B{i}. not from the book", p, 20)
    show("C. first half of line 17 of The Verdict", LINE17_PROMPT, 30)

    # ---- D. loss and perplexity -----------------------------------------------------------
    split = int(0.90 * len(book))
    loaders = {
        "Verdict train (mini saw it 10x)": create_dataloader_v1(book[:split], batch_size=2, max_length=256,
                                                                 stride=256, drop_last=False, shuffle=False),
        "Verdict validation (mini never trained on it)": create_dataloader_v1(
            book[split:], batch_size=2, max_length=256, stride=256, drop_last=False, shuffle=False),
    }
    print("\n### D. loss (lower is better), perplexity = e^loss in brackets")
    print(f"  {'dataset':<48}{'mini':>16}{'GPT-2':>18}")
    rows = []
    for label, loader in loaders.items():
        vals = [calc_loss_loader(loader, m, "cpu") for m, _ in models.values()]
        rows.append((label, vals))
    rows.append(("Fresh text: my own blog intro (Dec 2026)",
                 [text_loss(m, tok, FRESH_TEXT) for m, _ in models.values()]))
    for label, (a, b) in rows:
        print(f"  {label:<48}{a:>7.3f} ({math.exp(a):>7,.0f}){b:>9.3f} ({math.exp(b):>6,.0f})")
    for name, i in zip(models, (0, 1)):
        res[name]["loss"] = {label: vals[i] for label, vals in rows}

    (OUT / "compare_with_gpt2.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    plot(rows)


def plot(rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    labels = ["Verdict train\n(mini saw it 10x)", "Verdict validation\n(held out)", "My blog intro\n(Dec 2026, unseen)"]
    mini = [r[1][0] for r in rows]
    gpt2 = [r[1][1] for r in rows]
    x = range(len(labels))
    fig, ax = plt.subplots(figsize=(10, 5.4), dpi=150)
    b1 = ax.bar([i - 0.19 for i in x], mini, 0.36, color="#ea580c", label="my mini GPT (1 short story, 4 min)")
    b2 = ax.bar([i + 0.19 for i in x], gpt2, 0.36, color="#2563eb", label="OpenAI GPT-2 (WebText)")
    for bars in (b1, b2):
        for r in bars:
            ax.text(r.get_x() + r.get_width() / 2, r.get_height() + 0.1, f"{r.get_height():.2f}",
                    ha="center", fontsize=11)
    ax.set_xticks(list(x), labels)
    ax.set_ylabel("Cross-entropy loss (lower = better)")
    ax.set_title("Same architecture, different weights", loc="left", fontsize=14, fontweight="bold")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(frameon=False, loc="upper left")
    fig.text(0.01, 0.01, "Source: logs/compare_with_gpt2.txt, github.com/arvindkumar-ship-it/mini-llm", fontsize=9, color="#64748b")
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(OUT / "compare_with_gpt2_loss.png")
    print("\nchart -> logs/compare_with_gpt2_loss.png")


if __name__ == "__main__":
    with RunLog("compare_with_gpt2"):
        main()
