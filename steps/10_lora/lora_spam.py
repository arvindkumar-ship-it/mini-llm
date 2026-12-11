"""
Part 5, run 1: the spam classifier from step 8, but trained with LoRA instead of unfreezing the last block.

Same data, seed, optimizer (AdamW lr 5e-5, wd 0.1), batch 8, 5 epochs and padding as step 8. The only change:
every original weight is frozen, and every nn.Linear (attention, feed-forward and the new 2-class head)
gets a trainable LoRA update of rank r.

Compare with step 8: gpt2 + last_block + right padding = 95.67% test accuracy, 7,090,946 trainable params.

Run:  python steps/10_lora/lora_spam.py                    (--rank 16 --alpha 16 --pad right)
Log:  logs/lora_spam_r16.txt and .json  (+ _curves.png); LoRA weights in models/lora_spam_r16.pth
RAM:  ~2-3 GB  |  time: roughly 10-20 min on a laptop CPU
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
sys.path.insert(0, str(ROOT / "steps" / "08_spam_classifier"))
from finetune_spam import build, plot
from llm.classification import SpamDataset, calc_accuracy_loader, calc_loss_loader, train_classifier
from llm.lora import add_lora, count_params, freeze, lora_state_dict
from llm.memwatch import PeakRAM, free_ram_gb
from llm.paths import DATA_DIR, MODELS_DIR
from llm.runlog import RunLog


def run_name(args):
    return f"lora_spam_r{args.rank}" + ("_leftpad" if args.pad == "left" else "")


def main(args):
    name = run_name(args)
    print(f"free RAM before start: {free_ram_gb():.1f} GB")
    tok = tiktoken.get_encoding("gpt2")
    folder = DATA_DIR / "sms_spam"
    train_ds = SpamDataset(folder / "train.csv", tok, pad_side=args.pad)
    val_ds = SpamDataset(folder / "validation.csv", tok, max_length=train_ds.max_length, pad_side=args.pad)
    test_ds = SpamDataset(folder / "test.csv", tok, max_length=train_ds.max_length, pad_side=args.pad)
    torch.manual_seed(123)
    train_loader = DataLoader(train_ds, batch_size=8, shuffle=True, drop_last=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=8)
    test_loader = DataLoader(test_ds, batch_size=8)
    print(f"LoRA rank={args.rank} alpha={args.alpha}  pad={args.pad}  |  {len(train_ds)} / {len(val_ds)} / {len(test_ds)} "
          f"messages, padded to {train_ds.max_length} tokens")

    model, _ = build("gpt2")
    torch.manual_seed(123)
    model.out_head = torch.nn.Linear(model.out_head.in_features, 2)     # new 2-class head (as in step 8)
    total_before, _ = count_params(model)
    freeze(model)
    add_lora(model, rank=args.rank, alpha=args.alpha)
    total, trainable = count_params(model)
    print(f"parameters: {total_before:,} original (all frozen)  +  {trainable:,} LoRA  =  {total:,}")
    print(f"trainable: {trainable:,} ({trainable / total_before:.2%} of the original model)"
          f"  |  step 8 last_block trained 7,090,946")

    before = {k: calc_accuracy_loader(l, model) for k, l in
              [("train", train_loader), ("val", val_loader), ("test", test_loader)]}
    print("accuracy before fine-tuning: " + "  ".join(f"{k} {v * 100:.2f}%" for k, v in before.items()))

    start = time.time()
    torch.manual_seed(123)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=5e-5, weight_decay=0.1)
    with PeakRAM() as ram:
        hist = train_classifier(model, train_loader, val_loader, opt, num_epochs=5, eval_freq=50, eval_iter=5)
    minutes = (time.time() - start) / 60
    print(f"training took {minutes:.2f} min  |  peak RAM of this process: {ram.peak_gb:.2f} GB")

    after = {k: calc_accuracy_loader(l, model) for k, l in
             [("train", train_loader), ("val", val_loader), ("test", test_loader)]}
    print("accuracy after fine-tuning (all batches): "
          + "  ".join(f"{k} {v * 100:.2f}%" for k, v in after.items()))
    test_loss = calc_loss_loader(test_loader, model)
    print(f"test loss: {test_loss:.3f}")

    out = MODELS_DIR / f"{name}.pth"
    torch.save(lora_state_dict(model, extra_prefixes=("out_head.linear.",)), out)
    print(f"saved {out.name}: LoRA weights + head only, {out.stat().st_size / 2**20:.1f} MB "
          f"(step 8 saved the whole model, ~523 MB)")
    plot(hist, ROOT / "logs" / f"{name}_curves.png",
         f"gpt2 + LoRA r={args.rank}, pad={args.pad}: test accuracy {after['test'] * 100:.2f}%")
    (ROOT / "logs" / f"{name}.json").write_text(json.dumps(
        {"rank": args.rank, "alpha": args.alpha, "pad": args.pad, "params_original": total_before,
         "params_trainable": trainable, "minutes": minutes, "peak_ram_gb": ram.peak_gb,
         "acc_before": before, "acc_after": after, "test_loss": test_loss,
         "saved_mb": out.stat().st_size / 2**20, "history": hist}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--rank", type=int, default=16)
    p.add_argument("--alpha", type=float, default=16)
    p.add_argument("--pad", choices=["right", "left"], default="right")
    a = p.parse_args()
    with RunLog(run_name(a)):
        main(a)
