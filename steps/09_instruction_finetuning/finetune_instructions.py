"""
Instruction fine-tuning of GPT-2 medium (355M): all parameters, next-token loss on Alpaca-formatted
examples, 2 epochs. Prints the same 3 validation answers as load_gpt2_medium.py printed before training.

Needs models/gpt2_355M.pth (load_gpt2_medium.py). Uses ~8-10 GB RAM on CPU: close other apps.

Run:  python steps/09_instruction_finetuning/finetune_instructions.py            (--batch_size 8, as in the book)
      python steps/09_instruction_finetuning/finetune_instructions.py --batch_size 4   (less RAM, more steps)
      python steps/09_instruction_finetuning/finetune_instructions.py --train_blocks 12 (train only the last 12 of
          24 blocks + final norm + output head: ~2.5 GB less RAM for gradients and AdamW state)
Log:  logs/instruct_finetune.txt  (+ instruct_finetune_loss.png, instruct_finetune.json)
"""
import argparse
import json
import sys
import time
from functools import partial
from pathlib import Path

import tiktoken
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from llm.gpt2_weights import gpt2_config
from llm.instruction import (InstructionDataset, custom_collate_fn, download_and_load_file, format_input,
                             split_data)
from llm.model import GPTModel
from llm.paths import DATA_DIR, MODELS_DIR
from llm.runlog import RunLog
from llm.training import calc_loss_loader, train_model_simple

sys.path.insert(0, str(Path(__file__).resolve().parent))
from load_gpt2_medium import answer

OUT = MODELS_DIR / "gpt2_355M_instruct.pth"


def plot(train_losses, val_losses, tokens_seen, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    steps = [i * 5 for i in range(len(train_losses))]
    fig, ax = plt.subplots(figsize=(8, 4), dpi=130)
    ax.plot(steps, train_losses, label="train")
    ax.plot(steps, val_losses, "--", label="validation")
    ax.set_xlabel("step")
    ax.set_ylabel("loss")
    ax.set_title(f"GPT-2 355M instruction fine-tuning, 2 epochs ({tokens_seen[-1]:,} tokens)", loc="left", fontsize=10)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path)


def main(args):
    tok = tiktoken.get_encoding("gpt2")
    train, test, val = split_data(download_and_load_file(str(DATA_DIR / "instruction-data.json")))
    collate = partial(custom_collate_fn, allowed_max_length=1024)
    torch.manual_seed(123)
    train_loader = DataLoader(InstructionDataset(train, tok), batch_size=args.batch_size, collate_fn=collate,
                              shuffle=True, drop_last=True, num_workers=0)
    val_loader = DataLoader(InstructionDataset(val, tok), batch_size=args.batch_size, collate_fn=collate,
                            shuffle=False, drop_last=False, num_workers=0)
    print(f"train {len(train)} examples ({len(train_loader)} batches of {args.batch_size})  |  validation {len(val)}")

    model = GPTModel(gpt2_config("gpt2-medium (355M)"))
    model.load_state_dict(torch.load(MODELS_DIR / "gpt2_355M.pth", map_location="cpu", weights_only=True))
    model.eval()
    n_blocks = len(model.trf_blocks)
    if args.train_blocks < n_blocks:
        for p in model.parameters():
            p.requires_grad = False
        for part in list(model.trf_blocks[-args.train_blocks:]) + [model.final_norm, model.out_head]:
            for p in part.parameters():
                p.requires_grad = True
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"batch size {args.batch_size}  |  training the last {min(args.train_blocks, n_blocks)} of {n_blocks} blocks"
          f"  |  trainable parameters: {trainable:,} of {total:,} ({trainable / total:.0%})")
    with torch.no_grad():
        tl = calc_loss_loader(train_loader, model, "cpu", num_batches=5)
        vl = calc_loss_loader(val_loader, model, "cpu", num_batches=5)
    print(f"loss before fine-tuning: train {tl:.3f}, validation {vl:.3f}\n")

    start = time.time()
    torch.manual_seed(123)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=0.00005, weight_decay=0.1)
    train_losses, val_losses, tokens_seen = train_model_simple(
        model, train_loader, val_loader, opt, "cpu", num_epochs=2, eval_freq=5, eval_iter=5,
        start_context=format_input(val[0]), tokenizer=tok)
    minutes = (time.time() - start) / 60
    print(f"\ntraining took {minutes:.2f} min")

    torch.save(model.state_dict(), OUT)
    print(f"saved {OUT.name} ({OUT.stat().st_size / 2**20:,.0f} MB)")
    plot(train_losses, val_losses, tokens_seen, ROOT / "logs" / "instruct_finetune_loss.png")
    (ROOT / "logs" / "instruct_finetune.json").write_text(json.dumps(
        {"batch_size": args.batch_size, "train_blocks": args.train_blocks, "trainable_params": trainable, "minutes": minutes, "loss_before": {"train": tl, "val": vl}, "train_losses": train_losses,
         "val_losses": val_losses, "tokens_seen": tokens_seen}, indent=2), encoding="utf-8")

    model.eval()
    print("\nAFTER instruction fine-tuning (same 3 validation examples, greedy):")
    for entry in val[:3]:
        print("\n" + format_input(entry).split("### Instruction:\n")[1])
        print(f"  expected  : {entry['output']}")
        print(f"  fine-tuned: {answer(model, tok, entry)!r}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--batch_size", type=int, default=8)
    p.add_argument("--train_blocks", type=int, default=24, help="train only the last N transformer blocks")
    a = p.parse_args()
    with RunLog("instruct_finetune"):
        main(a)
