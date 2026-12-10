"""
Fine-tune a GPT into a spam classifier, with a choice of starting weights and of what trains.

  --base   gpt2    OpenAI GPT-2 small (models/gpt2_124M.pth, from step 7)
           mini    my model trained on The Verdict (models/mini_gpt_verdict_weights.pth, from step 7)
           random  the same architecture with random weights (no pretraining at all)
  --train  head        only the new 2-class output layer
           last_block  + last transformer block + final LayerNorm (default)
           all         every parameter
  --pad    right  message then <|endoftext|> padding (default, as in the book): the classifier reads a padding token
           left   padding then message: the classifier reads the message's own last token

Everything else is fixed: seed 123, AdamW lr 5e-5, weight decay 0.1, batch 8, 5 epochs.

Run:  python steps/08_spam_classifier/finetune_spam.py --base gpt2 --train last_block
Log:  logs/spam_<base>_<train>[_leftpad].txt and .json   (+ _curves.png)
"""
import argparse
import json
import sys
import time
from pathlib import Path

import tiktoken
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from llm.classification import (SpamDataset, calc_accuracy_loader, calc_loss_loader, prepare_classifier,
                                train_classifier)
from llm.gpt2_weights import gpt2_config
from llm.model import GPTModel
from llm.paths import DATA_DIR, MODELS_DIR
from llm.runlog import RunLog

MINI_CFG = {"vocab_size": 50257, "context_length": 256, "emb_dim": 768, "n_heads": 12,
            "n_layers": 12, "drop_rate": 0.0, "qkv_bias": False}
BASES = {"gpt2": (gpt2_config("gpt2-small (124M)"), "gpt2_124M.pth"),
         "mini": (MINI_CFG, "mini_gpt_verdict_weights.pth"),
         "random": (gpt2_config("gpt2-small (124M)"), None)}


def build(base):
    cfg, weights = BASES[base]
    torch.manual_seed(123)
    model = GPTModel(cfg)
    if weights:
        model.load_state_dict(torch.load(MODELS_DIR / weights, map_location="cpu", weights_only=True))
    return model, cfg


def plot(hist, path, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 3.6), dpi=130)
    a.plot(hist["step"], hist["train_loss"], label="train")
    a.plot(hist["step"], hist["val_loss"], "--", label="validation")
    a.set_xlabel("step"); a.set_ylabel("loss"); a.legend(frameon=False)
    ep = range(1, len(hist["train_acc"]) + 1)
    b.plot(ep, [v * 100 for v in hist["train_acc"]], marker="o", label="train")
    b.plot(ep, [v * 100 for v in hist["val_acc"]], "--", marker="o", label="validation")
    b.set_xlabel("epoch"); b.set_ylabel("accuracy (%)"); b.legend(frameon=False)
    for ax in (a, b):
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle(title, x=0.01, ha="left", fontsize=11)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def run_name(args):
    return f"spam_{args.base}_{args.train}" + ("_leftpad" if args.pad == "left" else "")


def main(args):
    name = run_name(args)
    tok = tiktoken.get_encoding("gpt2")
    folder = DATA_DIR / "sms_spam"
    train_ds = SpamDataset(folder / "train.csv", tok, pad_side=args.pad)
    val_ds = SpamDataset(folder / "validation.csv", tok, max_length=train_ds.max_length, pad_side=args.pad)
    test_ds = SpamDataset(folder / "test.csv", tok, max_length=train_ds.max_length, pad_side=args.pad)
    torch.manual_seed(123)
    train_loader = DataLoader(train_ds, batch_size=8, shuffle=True, drop_last=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=8)
    test_loader = DataLoader(test_ds, batch_size=8)
    print(f"base={args.base}  train={args.train}  pad={args.pad}  |  {len(train_ds)} / {len(val_ds)} / {len(test_ds)} messages, "
          f"padded to {train_ds.max_length} tokens  |  {len(train_loader)} batches of 8 per epoch")

    model, cfg = build(args.base)
    torch.manual_seed(123)
    model = prepare_classifier(model, args.train)
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"parameters: {total:,}  |  trainable: {trainable:,} ({trainable / total:.2%})")

    before = {k: calc_accuracy_loader(l, model) for k, l in
              [("train", train_loader), ("val", val_loader), ("test", test_loader)]}
    print("accuracy before fine-tuning: " + "  ".join(f"{k} {v * 100:.2f}%" for k, v in before.items()))

    start = time.time()
    torch.manual_seed(123)
    opt = torch.optim.AdamW(model.parameters(), lr=5e-5, weight_decay=0.1)
    hist = train_classifier(model, train_loader, val_loader, opt, num_epochs=5, eval_freq=50, eval_iter=5)
    minutes = (time.time() - start) / 60
    print(f"training took {minutes:.2f} min")

    after = {k: calc_accuracy_loader(l, model) for k, l in
             [("train", train_loader), ("val", val_loader), ("test", test_loader)]}
    print("accuracy after fine-tuning (all batches): "
          + "  ".join(f"{k} {v * 100:.2f}%" for k, v in after.items()))
    test_loss = calc_loss_loader(test_loader, model)
    print(f"test loss: {test_loss:.3f}")

    torch.save(model.state_dict(), MODELS_DIR / f"{name}.pth")
    plot(hist, ROOT / "logs" / f"{name}_curves.png",
         f"{args.base} base, train={args.train}, pad={args.pad}: test accuracy {after['test'] * 100:.2f}%")
    (ROOT / "logs" / f"{name}.json").write_text(json.dumps(
        {"base": args.base, "train": args.train, "pad": args.pad, "params_total": total, "params_trainable": trainable,
         "max_length": train_ds.max_length, "minutes": minutes, "acc_before": before, "acc_after": after,
         "test_loss": test_loss, "history": hist}, indent=2), encoding="utf-8")
    print(f"saved models/{name}.pth, logs/{name}_curves.png, logs/{name}.json")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--base", choices=list(BASES), default="gpt2")
    p.add_argument("--train", choices=["head", "last_block", "all"], default="last_block")
    p.add_argument("--pad", choices=["right", "left"], default="right")
    a = p.parse_args()
    with RunLog(run_name(a)):
        main(a)
