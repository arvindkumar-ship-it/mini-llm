"""
Part 11: pretraining my GPT (llm/model.py, the same class as step 3) from scratch on TinyStories,
on Kaggle's 2x Tesla T4 with DistributedDataParallel. Nothing here runs on the laptop.

What multi-GPU training adds, all in this file:
  DDP              one process per GPU, each with a full copy of the model; after backward, gradients are
                   averaged across GPUs (all-reduce over NCCL), so every copy takes the same step
  data sharding    each process samples different batches (its own random seed)
  fp16 autocast    T4 tensor cores run float16 matmuls; GradScaler keeps small gradients from underflowing
  grad accumulation several micro-batches per optimizer step; no_sync() skips the all-reduce until the last one
  warmup + cosine  learning rate rises linearly, then decays along a cosine
  grad clipping    caps the gradient norm at 1.0

Run on Kaggle (Accelerator: GPU T4 x2):
  torchrun --standalone --nproc_per_node=1 steps/16_multi_gpu/train_ddp.py --bench      # 1 GPU speed
  torchrun --standalone --nproc_per_node=2 steps/16_multi_gpu/train_ddp.py --bench      # 2 GPU speed
  torchrun --standalone --nproc_per_node=2 steps/16_multi_gpu/train_ddp.py              # real run
Logs: logs/ddp_bench_<n>gpu.txt, logs/ddp_train.txt (+ .json, ddp_train_loss.png); model: models/tinystories_gpt.pth
"""
import argparse
import json
import math
import os
import sys
import time
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from llm.model import GPTModel
from llm.paths import DATA_DIR, MODELS_DIR
from llm.runlog import RunLog

CFG = {"vocab_size": 50257, "context_length": 256, "emb_dim": 512, "n_heads": 8, "n_layers": 8,
       "drop_rate": 0.0, "qkv_bias": False}


def setup():
    if "RANK" not in os.environ:                         # plain `python ...`: behave like 1 process
        os.environ.update(RANK="0", WORLD_SIZE="1", LOCAL_RANK="0", MASTER_ADDR="127.0.0.1", MASTER_PORT="29511")
    cuda = torch.cuda.is_available()
    dist.init_process_group("nccl" if cuda else "gloo")
    rank, world, local = dist.get_rank(), dist.get_world_size(), int(os.environ["LOCAL_RANK"])
    device = torch.device(f"cuda:{local}" if cuda else "cpu")
    if cuda:
        torch.cuda.set_device(device)
    return rank, world, device, cuda


def get_batch(data, batch, ctx, gen, device):
    ix = torch.randint(len(data) - ctx - 1, (batch,), generator=gen)
    x = torch.stack([torch.from_numpy(data[i:i + ctx].astype(np.int64)) for i in ix])
    y = torch.stack([torch.from_numpy(data[i + 1:i + 1 + ctx].astype(np.int64)) for i in ix])
    return x.to(device, non_blocking=True), y.to(device, non_blocking=True)


def lr_at(step, total, peak, warmup):
    if step < warmup:
        return peak * (step + 1) / warmup
    progress = (step - warmup) / max(1, total - warmup)
    return peak * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * progress)))   # cosine down to 10% of peak


@torch.no_grad()
def val_loss(model, val, args, gen, device, amp, world):
    model.eval()
    total = torch.zeros(1, device=device)
    for _ in range(args.eval_batches):
        x, y = get_batch(val, args.micro_batch, CFG["context_length"], gen, device)
        with amp:
            logits = model(x)
        total += F.cross_entropy(logits.float().flatten(0, 1), y.flatten())
    dist.all_reduce(total)                               # average over all GPUs' batches
    model.train()
    return (total / (args.eval_batches * world)).item()


def copied_ngrams(text, train_text, n=8):
    words = text.split()
    grams = [" ".join(words[i:i + n]) for i in range(len(words) - n + 1)]
    if not grams:
        return 0, 0
    return sum(g in train_text for g in grams), len(grams)


def plot(hist, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8, 4.5), dpi=130)
    tok = [h["tokens"] / 1e6 for h in hist]
    ax.plot(tok, [h["train"] for h in hist], label="train (recent micro-batches)")
    ax.plot(tok, [h["val"] for h in hist], "--", label="validation (unseen stories)")
    ax.set_xlabel("tokens seen (millions)")
    ax.set_ylabel("cross-entropy loss")
    ax.set_title("My GPT pretrained from scratch on TinyStories, 2x T4 (DDP)", loc="left", fontsize=10)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path)


def main(args, rank, world, device, cuda):
    master = rank == 0
    say = print if master else (lambda *a, **k: None)
    train = np.load(DATA_DIR / "tinystories" / "train.npy", mmap_mode="r")
    val = np.load(DATA_DIR / "tinystories" / "val.npy", mmap_mode="r")
    gen = torch.Generator().manual_seed(1000 + rank)     # each GPU draws different batches
    vgen = torch.Generator().manual_seed(5000 + rank)

    torch.manual_seed(123)                               # same initial weights on every GPU
    model = GPTModel(CFG).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    ddp = DDP(model, device_ids=[device.index] if cuda else None)
    use_fp16 = cuda and not args.fp32
    amp = torch.autocast("cuda", dtype=torch.float16) if use_fp16 else nullcontext()
    scaler = torch.amp.GradScaler("cuda", enabled=use_fp16)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.1,
                            fused=cuda)

    ctx = CFG["context_length"]
    tokens_per_step = args.micro_batch * ctx * args.accum * world
    steps = args.bench_steps + 10 if args.bench else args.steps
    gpus = ", ".join(torch.cuda.get_device_name(i) for i in range(world)) if cuda else "CPU"
    say(f"devices: {world} x [{gpus}]  |  backend {dist.get_backend()}  |  {'float16 autocast' if use_fp16 else 'float32'}")
    say(f"model: my GPTModel, {CFG['n_layers']} layers, {CFG['emb_dim']} dims, {CFG['n_heads']} heads, "
        f"context {ctx}  ->  {n_params:,} parameters")
    say(f"data: {len(train):,} training tokens, {len(val):,} validation tokens")
    say(f"batch: {args.micro_batch} sequences x {ctx} tokens x {args.accum} accumulation x {world} GPU(s) = "
        f"{tokens_per_step:,} tokens per optimizer step  |  {steps} steps  |  peak lr {args.lr}, warmup {args.warmup}")

    hist, recent = [], []
    t_start = time.time()
    t_bench = None
    for step in range(steps):
        if args.bench and step == 10:                    # skip the first steps (CUDA warm-up) when timing
            if cuda:
                torch.cuda.synchronize()
            t_bench = time.time()
        for g in opt.param_groups:
            g["lr"] = lr_at(step, steps, args.lr, args.warmup)
        for micro in range(args.accum):
            x, y = get_batch(train, args.micro_batch, ctx, gen, device)
            sync = micro == args.accum - 1
            with (nullcontext() if sync else ddp.no_sync()):  # all-reduce only after the last micro-batch
                with amp:
                    logits = ddp(x)
                    loss = F.cross_entropy(logits.float().flatten(0, 1), y.flatten()) / args.accum
                scaler.scale(loss).backward()
            recent.append(loss.item() * args.accum)
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        opt.zero_grad(set_to_none=True)

        if not args.bench and ((step + 1) % args.eval_every == 0 or step + 1 == steps):
            v = val_loss(ddp, val, args, vgen, device, amp, world)
            tr = sum(recent) / len(recent)
            recent = []
            elapsed = time.time() - t_start
            hist.append({"step": step + 1, "tokens": (step + 1) * tokens_per_step, "train": tr, "val": v,
                         "minutes": elapsed / 60})
            eta = elapsed / (step + 1) * (steps - step - 1) / 60
            say(f"step {step + 1:5}/{steps}: train {tr:.3f}  val {v:.3f}  |  {(step + 1) * tokens_per_step / 1e6:6.1f}M tokens  |  "
                f"{(step + 1) * tokens_per_step / elapsed:,.0f} tokens/s  |  {elapsed / 60:.1f} min, ~{eta:.0f} min left", flush=True)

    if cuda:
        torch.cuda.synchronize()
    if args.bench:
        sec = time.time() - t_bench
        tps = args.bench_steps * tokens_per_step / sec
        mem = torch.cuda.max_memory_allocated(device) / 2**30 if cuda else 0
        say(f"\nBENCH {world} GPU(s): {args.bench_steps} steps in {sec:.1f} s  ->  {tps:,.0f} tokens/s in total, "
            f"{tps / world:,.0f} per GPU  |  peak GPU memory {mem:.2f} GB on GPU 0")
        if master:
            (ROOT / "logs" / f"ddp_bench_{world}gpu.json").write_text(json.dumps(
                {"gpus": world, "tokens_per_s": tps, "per_gpu": tps / world, "seconds": sec,
                 "steps": args.bench_steps, "tokens_per_step": tokens_per_step, "peak_gpu_gb": mem}, indent=1))
            other = ROOT / "logs" / f"ddp_bench_{3 - world}gpu.json" if world in (1, 2) else None
            if other and other.exists():
                o = json.loads(other.read_text())
                one, two = (o, {"tokens_per_s": tps}) if world == 2 else ({"tokens_per_s": tps}, o)
                speedup = two["tokens_per_s"] / one["tokens_per_s"]
                say(f"2 GPUs vs 1 GPU: {speedup:.2f}x faster  ->  scaling efficiency {speedup / 2:.0%}")
        return

    minutes = (time.time() - t_start) / 60
    if master:
        mem = torch.cuda.max_memory_allocated(device) / 2**30 if cuda else 0
        say(f"\ntrained {steps} steps, {steps * tokens_per_step / 1e6:.0f}M tokens in {minutes:.1f} min  |  "
            f"peak GPU memory {mem:.2f} GB  |  final train {hist[-1]['train']:.3f}, val {hist[-1]['val']:.3f}")
        MODELS_DIR.mkdir(exist_ok=True)
        torch.save(model.state_dict(), MODELS_DIR / "tinystories_gpt.pth")
        plot(hist, ROOT / "logs" / "ddp_train_loss.png")

        import tiktoken
        from llm.generation import generate
        enc = tiktoken.get_encoding("gpt2")
        train_text = (DATA_DIR / "tinystories" / "train.txt").read_text(encoding="utf-8")
        model.eval()
        torch.manual_seed(7)
        samples = []
        for prompt in ["Once upon a time, there was a little dog named", "Lily wanted to bake a cake, but",
                       "The sun was hot, so Tom and his sister"]:
            ids = torch.tensor([enc.encode(prompt)], device=device)
            with amp:
                out = generate(model, ids, 120, ctx, temperature=0.8, top_k=40, eos_id=enc.eot_token)
            text = enc.decode(out[0].tolist())
            copied, total = copied_ngrams(text[len(prompt):], train_text)
            samples.append({"prompt": prompt, "text": text, "copied_8grams": copied, "total_8grams": total})
            say(f"\n{text}\n  -> {copied} of {total} 8-word sequences appear word for word in the 300 MB of training text")
        c, t = sum(s["copied_8grams"] for s in samples), sum(s["total_8grams"] for s in samples)
        say(f"\ncopying check: {c}/{t} 8-word sequences copied ({c / max(t, 1):.0%}). "
            f"Step 5's model on The Verdict repeated whole lines of the book.")
        (ROOT / "logs" / "ddp_train.json").write_text(json.dumps(
            {"cfg": CFG, "params": n_params, "gpus": world, "steps": steps, "tokens_per_step": tokens_per_step,
             "minutes": minutes, "peak_gpu_gb": mem, "history": hist, "samples": samples}, indent=1), encoding="utf-8")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--bench", action="store_true", help="time 50 steps, no evaluation")
    p.add_argument("--bench_steps", type=int, default=50)
    p.add_argument("--steps", type=int, default=3000)
    p.add_argument("--micro_batch", type=int, default=16)
    p.add_argument("--accum", type=int, default=2)
    p.add_argument("--lr", type=float, default=6e-4)
    p.add_argument("--warmup", type=int, default=200)
    p.add_argument("--eval_every", type=int, default=250)
    p.add_argument("--eval_batches", type=int, default=20)
    p.add_argument("--fp32", action="store_true")
    a = p.parse_args()
    rank, world, device, cuda = setup()
    name = f"ddp_bench_{world}gpu" if a.bench else "ddp_train"
    try:
        if rank == 0:
            with RunLog(name):
                main(a, rank, world, device, cuda)
        else:
            main(a, rank, world, device, cuda)
    finally:
        dist.destroy_process_group()
