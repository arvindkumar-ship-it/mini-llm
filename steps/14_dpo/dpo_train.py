"""
Part 9: preference tuning with DPO (llm/dpo.py) on top of step 9's instruction model.

Data: the book's 1,100 instruction examples, each with a 'chosen' and a 'rejected' answer
(same split as step 9: 935 train / 110 test / 55 validation).
Policy: step 9's GPT-2 355M instruction model + LoRA r=16 on every Linear (only LoRA trains).
Reference: the same model before training. Because LoRA's B starts at zero, the policy at step 0
IS the reference, so the reference log-probs are computed once up front: no second 1.6 GB model in RAM.

Run:  python steps/14_dpo/dpo_train.py                (--lr 1e-5 --beta 0.1 --batch 4)
Needs models/gpt2_355M_instruct.pth (step 9).
Log:  logs/dpo_train.txt  (+ dpo_train.json, dpo_train.png); saves models/gpt2_355M_dpo_lora.pth
RAM:  ~3-4 GB peak (gradient checkpointing). Time: ~30 min on a laptop CPU.
"""
import argparse
import json
import random
import sys
import time
from pathlib import Path

import tiktoken
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "steps" / "09_instruction_finetuning"))
from load_gpt2_medium import answer
from llm.dpo import PREF_URL, PreferenceDataset, answer_logprob, checkpointed, collate, dpo_loss
from llm.gpt2_weights import gpt2_config
from llm.instruction import download_and_load_file, format_input, split_data
from llm.lora import add_lora, count_params, freeze, lora_state_dict
from llm.memwatch import PeakRAM, free_ram_gb
from llm.model import GPTModel
from llm.paths import DATA_DIR, MODELS_DIR
from llm.runlog import RunLog

OUT = MODELS_DIR / "gpt2_355M_dpo_lora.pth"
MAX_LEN = 256


def batches(ds, idx, size):
    return [collate([ds[i] for i in idx[s:s + size]], max_len=MAX_LEN) for s in range(0, len(idx), size)]


@torch.no_grad()
def logprobs(model, bs):
    return [(answer_logprob(model, c, cm), answer_logprob(model, r, rm)) for c, cm, r, rm in bs]


@torch.no_grad()
def evaluate(model, val_b, val_ref, beta):
    losses, acc, margins, prefer, n = [], 0, [], 0, 0
    for (c, cm, r, rm), (rc, rr) in zip(val_b, val_ref):
        pc, pr = answer_logprob(model, c, cm), answer_logprob(model, r, rm)
        loss, cr, rj = dpo_loss(pc, pr, rc, rr, beta)
        losses.append(loss.item() * len(pc))
        acc += (cr > rj).sum().item()
        margins += (cr - rj).tolist()
        prefer += (pc > pr).sum().item()                    # raw: is chosen simply more likely than rejected?
        n += len(pc)
    return {"loss": sum(losses) / n, "reward_acc": acc / n, "margin": sum(margins) / n, "prefers_chosen": prefer / n}


def plot(hist, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    s = [h["step"] for h in hist]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 4), dpi=130)
    a1.plot(s, [h["train_loss"] for h in hist], label="train (last 20 steps)")
    a1.plot(s, [h["val"]["loss"] for h in hist], "--", label="validation")
    a1.axhline(0.6931, color="gray", lw=0.8, ls=":")
    a1.set_title("DPO loss (0.693 = no preference yet)", loc="left", fontsize=10)
    a2.plot(s, [h["val"]["margin"] for h in hist], color="#2e75b6")
    a2.set_title("validation reward margin (chosen - rejected)", loc="left", fontsize=10)
    for a in (a1, a2):
        a.set_xlabel("step")
        a.spines[["top", "right"]].set_visible(False)
    a1.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path)


def main(args):
    free = free_ram_gb()
    print(f"free RAM before start: {free:.1f} GB")
    if free < 5:
        sys.exit("need at least 5 GB free RAM: close other apps (browser tabs, Ollama) and run again")

    tok = tiktoken.get_encoding("gpt2")
    data = download_and_load_file(str(DATA_DIR / "instruction-data-with-preference.json"), url=PREF_URL)
    train, test, val = split_data(data)
    if args.limit:
        train = train[:args.limit]
    ex = val[0]
    print(f"{len(data)} examples -> train {len(train)} / test {len(test)} / validation {len(val)}")
    print(f"example: {ex['instruction']!r}\n  chosen  : {ex['chosen']!r}\n  rejected: {ex['rejected']!r}")

    model = GPTModel(gpt2_config("gpt2-medium (355M)"))
    model.load_state_dict(torch.load(MODELS_DIR / "gpt2_355M_instruct.pth", map_location="cpu", weights_only=True,
                                     mmap=True))
    model.eval()
    before = [answer(model, tok, e) for e in val[:3]]
    total, _ = count_params(model)
    freeze(model)
    torch.manual_seed(123)
    add_lora(model, rank=16, alpha=16)
    model.eval()                                            # dropout is 0 anyway; keeps runs deterministic
    _, trainable = count_params(model)
    print(f"policy: step 9 model + LoRA r=16, trainable {trainable:,} ({trainable / total:.2%})  |  "
          f"beta {args.beta}, lr {args.lr}, batch {args.batch}, 1 epoch, answers cut at {MAX_LEN} tokens")

    train_ds, val_ds = PreferenceDataset(train, tok), PreferenceDataset(val, tok)
    order = list(range(len(train_ds)))
    random.Random(123).shuffle(order)
    train_b = batches(train_ds, order, args.batch)
    val_b = batches(val_ds, list(range(len(val_ds))), 8)

    with PeakRAM() as ram:
        t0 = time.time()
        train_ref, val_ref = logprobs(model, train_b), logprobs(model, val_b)
        print(f"reference log-probs for {len(train_ds) + len(val_ds)} pairs computed in {(time.time() - t0) / 60:.1f} min")

        hist = [{"step": 0, "train_loss": 0.6931, "val": evaluate(model, val_b, val_ref, args.beta)}]
        v = hist[0]["val"]
        print(f"step   0: val loss {v['loss']:.3f}  reward acc {v['reward_acc']:.0%}  margin {v['margin']:+.3f}  "
              f"| model already finds chosen more likely in {v['prefers_chosen']:.0%} of pairs")

        opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=0.01)
        fwd = checkpointed(model)                           # training forward: gradient checkpointing saves RAM
        start, recent = time.time(), []
        for step, ((c, cm, r, rm), (rc, rr)) in enumerate(zip(train_b, train_ref), start=1):
            model.train()
            pc, pr = answer_logprob(fwd, c, cm), answer_logprob(fwd, r, rm)
            loss, _, _ = dpo_loss(pc, pr, rc, rr, args.beta)
            opt.zero_grad()
            loss.backward()
            opt.step()
            model.eval()
            recent.append(loss.item())
            if step % 20 == 0 or step == len(train_b):
                v = evaluate(model, val_b, val_ref, args.beta)
                hist.append({"step": step, "train_loss": sum(recent) / len(recent), "val": v})
                print(f"step {step:3}/{len(train_b)}: train loss {sum(recent) / len(recent):.3f}  val loss {v['loss']:.3f}  "
                      f"reward acc {v['reward_acc']:.0%}  margin {v['margin']:+.3f}  prefers chosen {v['prefers_chosen']:.0%}  "
                      f"({(time.time() - start) / 60:.1f} min)", flush=True)
                recent = []
        minutes = (time.time() - start) / 60
    print(f"\ntraining took {minutes:.1f} min  |  peak RAM of this process: {ram.peak_gb:.2f} GB")

    torch.save(lora_state_dict(model), OUT)
    print(f"saved {OUT.name} ({OUT.stat().st_size / 2**20:.1f} MB, LoRA only)")
    plot(hist, ROOT / "logs" / "dpo_train.png")

    after = [answer(model, tok, e) for e in val[:3]]
    print("\nsame 3 validation prompts, greedy, BEFORE vs AFTER DPO:")
    for e, b, a in zip(val[:3], before, after):
        print(f"\n{format_input(e).split('### Instruction:')[1].strip()}")
        print(f"  chosen (preferred): {e['chosen']!r}")
        print(f"  before DPO        : {b!r}")
        print(f"  after DPO         : {a!r}")

    (ROOT / "logs" / "dpo_train.json").write_text(json.dumps({
        "beta": args.beta, "lr": args.lr, "batch": args.batch, "train_pairs": len(train), "trainable": trainable,
        "minutes": minutes, "peak_ram_gb": ram.peak_gb, "history": hist,
        "examples": [{"instruction": e["instruction"], "chosen": e["chosen"], "rejected": e["rejected"],
                      "before": b, "after": a} for e, b, a in zip(val[:3], before, after)],
    }, indent=1, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--beta", type=float, default=0.1)
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--limit", type=int, default=0, help="use only the first N training pairs (0 = all)")
    a = p.parse_args()
    with RunLog("dpo_train"):
        main(a)
