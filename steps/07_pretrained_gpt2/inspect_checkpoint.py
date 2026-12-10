"""
What is inside models/mini_gpt_verdict.pth (saved by step 5), and why is it ~1.9 GB?

Breaks the file into model weights vs AdamW optimizer state, checks the reloaded model still
writes the same epoch-10 sentence as logs/run1_10epochs.txt, then saves a weights-only copy
(models/mini_gpt_verdict_weights.pth) and checks it reloads bit-for-bit.

Run:  python steps/07_pretrained_gpt2/inspect_checkpoint.py
Log:  logs/inspect_checkpoint.txt
"""
import sys
import time
from pathlib import Path

import tiktoken
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from llm.model import GPTModel, generate_text_simple
from llm.paths import MODELS_DIR
from llm.runlog import RunLog
from llm.training import text_to_token_ids, token_ids_to_text

CFG = {"vocab_size": 50257, "context_length": 256, "emb_dim": 768,
       "n_heads": 12, "n_layers": 12, "drop_rate": 0.1, "qkv_bias": False}
CKPT = MODELS_DIR / "mini_gpt_verdict.pth"
WEIGHTS = MODELS_DIR / "mini_gpt_verdict_weights.pth"
MB = 2 ** 20


def nbytes(tensors):
    return sum(t.numel() * t.element_size() for t in tensors)


def main():
    t0 = time.time()
    ckpt = torch.load(CKPT, map_location="cpu", weights_only=True)
    t_full = time.time() - t0
    model_sd, opt_sd = ckpt["model_state_dict"], ckpt["optimizer_state_dict"]
    parts = {"model weights": nbytes(model_sd.values()),
             "AdamW exp_avg (m)": nbytes(s["exp_avg"] for s in opt_sd["state"].values()),
             "AdamW exp_avg_sq (v)": nbytes(s["exp_avg_sq"] for s in opt_sd["state"].values())}
    total = sum(parts.values())

    print(f"{CKPT.name}: {CKPT.stat().st_size / MB:,.1f} MB on disk, keys {list(ckpt)}")
    for k, b in parts.items():
        print(f"  {k:<22}{b / MB:>9,.1f} MB  {b / total:>6.1%}")

    model = GPTModel(CFG)
    model.load_state_dict(model_sd)
    model.eval()
    trainable = sum(p.numel() for p in model.parameters())
    buffers = len(list(model.buffers()))
    print(f"tensors in state_dict: {len(model_sd)} ({buffers} causal-mask buffers + "
          f"{len(model_sd) - buffers} trained)  |  tracked by AdamW: {len(opt_sd['state'])}")
    print(f"trainable parameters: {trainable:,}")
    g = opt_sd["param_groups"][0]
    print(f"AdamW step: {int(opt_sd['state'][0]['step'])}  lr={g['lr']}  betas={g['betas']}  "
          f"weight_decay={g['weight_decay']}")

    tok = tiktoken.get_encoding("gpt2")
    with torch.no_grad():
        ids = generate_text_simple(model, text_to_token_ids("Every effort moves you", tok), 50, 256)
    text = token_ids_to_text(ids, tok).replace("\n", " ")
    logged = [l for l in (ROOT / "logs" / "run1_10epochs.txt").read_text(encoding="utf-8").splitlines()
              if l.startswith("Every effort")][-1]
    print(f"\nreloaded model, greedy:\n  {text}")
    print(f"same as epoch-10 line in logs/run1_10epochs.txt: {text.rstrip() == logged.rstrip()}")

    torch.save(model.state_dict(), WEIGHTS)
    fresh = GPTModel(CFG)
    t0 = time.time()
    fresh.load_state_dict(torch.load(WEIGHTS, map_location="cpu", weights_only=True))
    t_weights = time.time() - t0
    fresh.eval()
    x = text_to_token_ids("Every effort moves you", tok)
    with torch.no_grad():
        same_logits = torch.equal(model(x), fresh(x))
    same_tensors = all(torch.equal(a, b) for a, b in zip(model.state_dict().values(), fresh.state_dict().values()))
    print(f"\n{WEIGHTS.name}: {WEIGHTS.stat().st_size / MB:,.1f} MB "
          f"({WEIGHTS.stat().st_size / CKPT.stat().st_size:.1%} of the checkpoint)")
    print(f"load time: {t_full:.1f} s full checkpoint vs {t_weights:.1f} s weights only")
    print(f"tensors identical: {same_tensors}  |  logits identical: {same_logits}")

    opt = torch.optim.AdamW(model.parameters(), lr=0.0004, weight_decay=0.1)
    opt.load_state_dict(opt_sd)
    print(f"optimizer state restored, next step would be {int(opt_sd['state'][0]['step']) + 1}")


if __name__ == "__main__":
    with RunLog("inspect_checkpoint"):
        main()
