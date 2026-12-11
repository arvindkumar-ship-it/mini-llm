"""
Part 5, run 2: instruction fine-tuning of GPT-2 medium (355M) with LoRA on ALL 24 blocks.

In step 9 the full model did not fit in ~7.4 GB of free RAM, so the first 12 blocks were frozen and the last 12
trained (202,619,904 trainable params). Here every original weight is frozen and every nn.Linear in the model
gets a small trainable LoRA update, so all 24 blocks (and the output head) can adapt.

Everything else is the same as step 9: same 935 training examples, Alpaca format, custom collate with -100
masking, seed 123, AdamW lr 5e-5 wd 0.1, batch 8, 2 epochs, eval every 5 steps.

Needs models/gpt2_355M.pth (step 9, load_gpt2_medium.py).

Run:  python steps/10_lora/lora_instructions.py                (--rank 16 --alpha 16)
Log:  logs/lora_instruct.txt  (+ lora_instruct.json, lora_instruct_loss.png)
Saves models/gpt2_355M_instruct_lora.pth (LoRA weights only, a few tens of MB)
RAM:  aim < 6 GB  |  time: roughly 30-45 min on a laptop CPU. Close other apps first.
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
sys.path.insert(0, str(ROOT / "steps" / "09_instruction_finetuning"))
from load_gpt2_medium import answer
from llm.gpt2_weights import gpt2_config
from llm.instruction import (InstructionDataset, custom_collate_fn, download_and_load_file, format_input,
                             split_data)
from llm.lora import add_lora, count_params, freeze, lora_state_dict
from llm.memwatch import PeakRAM, free_ram_gb
from llm.model import GPTModel
from llm.paths import DATA_DIR, MODELS_DIR
from llm.runlog import RunLog
from llm.training import calc_loss_loader, train_model_simple

OUT = MODELS_DIR / "gpt2_355M_instruct_lora.pth"


def plot(train_losses, val_losses, path, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    steps = [i * 5 for i in range(len(train_losses))]
    fig, ax = plt.subplots(figsize=(8, 4), dpi=130)
    ax.plot(steps, train_losses, label="train")
    ax.plot(steps, val_losses, "--", label="validation")
    ax.set_xlabel("step")
    ax.set_ylabel("loss")
    ax.set_title(title, loc="left", fontsize=10)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path)


def train_state_mb(n_params):
    """Memory for gradients + AdamW's two moment buffers of the trainable params, float32."""
    return n_params * 4 * 3 / 2**20


def main(args):
    print(f"free RAM before start: {free_ram_gb():.1f} GB")
    tok = tiktoken.get_encoding("gpt2")
    train, test, val = split_data(download_and_load_file(str(DATA_DIR / "instruction-data.json")))
    collate = partial(custom_collate_fn, allowed_max_length=1024)
    torch.manual_seed(123)
    train_loader = DataLoader(InstructionDataset(train, tok), batch_size=8, collate_fn=collate,
                              shuffle=True, drop_last=True, num_workers=0)
    val_loader = DataLoader(InstructionDataset(val, tok), batch_size=8, collate_fn=collate,
                            shuffle=False, drop_last=False, num_workers=0)
    print(f"train {len(train)} examples ({len(train_loader)} batches of 8)  |  validation {len(val)}")

    model = GPTModel(gpt2_config("gpt2-medium (355M)"))
    model.load_state_dict(torch.load(MODELS_DIR / "gpt2_355M.pth", map_location="cpu", weights_only=True))
    total_before, _ = count_params(model)
    freeze(model)
    torch.manual_seed(123)
    add_lora(model, rank=args.rank, alpha=args.alpha)
    model.eval()
    _, trainable = count_params(model)
    step9 = 202_619_904
    print(f"LoRA rank={args.rank} alpha={args.alpha} on every Linear in all 24 blocks + output head")
    print(f"trainable parameters: {trainable:,} ({trainable / total_before:.2%} of {total_before:,})")
    print(f"step 9 (last 12 blocks unfrozen) trained {step9:,}  ->  {step9 / trainable:.0f}x more than LoRA")
    print(f"gradients + AdamW state for trainable params: LoRA {train_state_mb(trainable):,.0f} MB  vs  "
          f"step 9 {train_state_mb(step9):,.0f} MB")
    with torch.no_grad():
        tl = calc_loss_loader(train_loader, model, "cpu", num_batches=5)
        vl = calc_loss_loader(val_loader, model, "cpu", num_batches=5)
    print(f"loss before fine-tuning: train {tl:.3f}, validation {vl:.3f}\n")

    start = time.time()
    torch.manual_seed(123)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=0.1)
    with PeakRAM() as ram:
        train_losses, val_losses, tokens_seen = train_model_simple(
            model, train_loader, val_loader, opt, "cpu", num_epochs=2, eval_freq=5, eval_iter=5,
            start_context=format_input(val[0]), tokenizer=tok)
    minutes = (time.time() - start) / 60
    print(f"\ntraining took {minutes:.2f} min  |  peak RAM of this process: {ram.peak_gb:.2f} GB")

    torch.save(lora_state_dict(model), OUT)
    print(f"saved {OUT.name}: LoRA weights only, {OUT.stat().st_size / 2**20:.1f} MB "
          f"(step 9 saved the whole model, ~1,646 MB)")
    plot(train_losses, val_losses, ROOT / "logs" / "lora_instruct_loss.png",
         f"GPT-2 355M + LoRA r={args.rank} (all 24 blocks), 2 epochs")
    (ROOT / "logs" / "lora_instruct.json").write_text(json.dumps(
        {"rank": args.rank, "alpha": args.alpha, "lr": args.lr, "trainable_params": trainable,
         "minutes": minutes, "peak_ram_gb": ram.peak_gb, "loss_before": {"train": tl, "val": vl},
         "train_losses": train_losses, "val_losses": val_losses, "tokens_seen": tokens_seen,
         "saved_mb": OUT.stat().st_size / 2**20}, indent=2), encoding="utf-8")

    model.eval()
    print("\nAFTER LoRA fine-tuning (same 3 validation examples as step 9, greedy):")
    for entry in val[:3]:
        print("\n" + format_input(entry).split("### Instruction:\n")[1])
        print(f"  expected: {entry['output']}")
        print(f"  LoRA    : {answer(model, tok, entry)!r}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--rank", type=int, default=16)
    p.add_argument("--alpha", type=float, default=16)
    p.add_argument("--lr", type=float, default=0.00005)
    a = p.parse_args()
    with RunLog("lora_instruct"):
        main(a)
