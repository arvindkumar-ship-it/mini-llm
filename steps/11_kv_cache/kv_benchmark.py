"""
Part 6: how much does a KV cache save? Same model, same prompt, same greedy decoding, with and without the cache.

Without cache: every step feeds the WHOLE sequence so far (the step 6 / step 9 way).
With cache:    the prompt goes in once, then one token per step (llm/kv_cache.py).

The KV model shares the very same weight tensors as the normal model (load_state_dict(assign=True)),
so no extra RAM for a second copy.

Run:  python steps/11_kv_cache/kv_benchmark.py --model 124M --new_tokens 500
      python steps/11_kv_cache/kv_benchmark.py --model 355M --new_tokens 500
Needs models/gpt2_124M.pth (step 7) or models/gpt2_355M.pth (step 9).
Log:  logs/kv_benchmark_<model>.txt  (+ .json, _steps.png)
"""
import argparse
import json
import statistics
import sys
import time
from pathlib import Path

import tiktoken
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from llm.gpt2_weights import gpt2_config
from llm.kv_cache import GPTModelKV, generate_kv
from llm.memwatch import PeakRAM, free_ram_gb
from llm.model import GPTModel
from llm.paths import MODELS_DIR
from llm.runlog import RunLog
from llm.training import text_to_token_ids, token_ids_to_text

MODELS = {"124M": ("gpt2-small (124M)", "gpt2_124M.pth"), "355M": ("gpt2-medium (355M)", "gpt2_355M.pth")}


def generate_no_cache(model, idx, max_new_tokens, step_times):
    """The normal greedy loop (same as llm.generation.generate with temperature 0), timed per step."""
    with torch.no_grad():
        for _ in range(max_new_tokens):
            t = time.perf_counter()
            logits = model(idx[:, -1024:])[:, -1, :]
            idx_next = torch.argmax(logits, dim=-1, keepdim=True)
            step_times.append(time.perf_counter() - t)
            idx = torch.cat((idx, idx_next), dim=1)
            if len(step_times) % 100 == 0:
                print(f"  no cache: {len(step_times)}/{max_new_tokens} tokens, "
                      f"{sum(step_times):.0f} s so far", flush=True)
    return idx


def plot(no_cache, kv, prompt_len, name, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 4.5))
    x = range(prompt_len + 1, prompt_len + len(no_cache) + 1)
    ax.plot(x, [t * 1000 for t in no_cache], lw=1.5, color="#c0504d", label="no cache: whole sequence every step")
    ax.plot(x[:len(kv)], [t * 1000 for t in kv], lw=1.5, color="#2e75b6", label="KV cache: one new token per step")
    ax.set_xlabel("sequence length (tokens)")
    ax.set_ylabel("time for one new token (ms)")
    ax.set_title(f"GPT-2 {name}: cost of each generated token, CPU")
    ax.grid(alpha=0.3)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)


def main(args):
    choose, fname = MODELS[args.model]
    cfg = gpt2_config(choose)
    print(f"free RAM before start: {free_ram_gb():.1f} GB  |  torch threads: {torch.get_num_threads()}")

    with PeakRAM() as ram:
        model = GPTModel(cfg)
        model.load_state_dict(torch.load(MODELS_DIR / fname, map_location="cpu", weights_only=True, mmap=True))
        model.eval()
        kv = GPTModelKV(cfg)
        kv.load_state_dict(model.state_dict(), assign=True)   # same tensors, not a copy
        kv.eval()
        print(f"model: GPT-2 {args.model}  |  KV model shares weights: "
              f"{kv.tok_emb.weight.data_ptr() == model.tok_emb.weight.data_ptr()}")

        tok = tiktoken.get_encoding("gpt2")
        idx = text_to_token_ids(args.prompt, tok)
        prompt_len = idx.shape[1]
        print(f"prompt: {args.prompt!r} ({prompt_len} tokens)  ->  {args.new_tokens} new tokens, greedy, no early stop")

        # warm-up so the first timed run doesn't pay one-off setup costs
        generate_no_cache(model, idx, 5, [])
        generate_kv(kv, idx, 5)

        print("running without cache (prints every 100 tokens)...", flush=True)
        t_no = []
        t0 = time.perf_counter()
        out_no = generate_no_cache(model, idx, args.new_tokens, t_no)
        sec_no = time.perf_counter() - t0

        print("running with KV cache...", flush=True)
        t_kv = []
        t0 = time.perf_counter()
        out_kv = generate_kv(kv, idx, args.new_tokens, step_times=t_kv)
        sec_kv = time.perf_counter() - t0

        # cache size at the end of a run (generate_kv frees it, so fill it once more to measure)
        with torch.no_grad():
            kv.reset_cache()
            kv(out_kv[:, :-1], use_cache=True)
            cache_mb = kv.cache_bytes() / 2**20
            cached_tokens = kv.current_pos
            kv.reset_cache()

    same = torch.equal(out_no, out_kv)
    n_layers, d = cfg["n_layers"], cfg["emb_dim"]
    per_token_kb = 2 * n_layers * d * 4 / 1024          # K and V, every layer, float32
    print(f"\nsame {args.new_tokens} tokens with and without cache: {same}")
    print(f"no cache : {sec_no:6.1f} s  |  {args.new_tokens / sec_no:5.1f} tokens/s  |  "
          f"first token {t_no[0] * 1000:.0f} ms, last token {t_no[-1] * 1000:.0f} ms")
    print(f"KV cache : {sec_kv:6.1f} s  |  {args.new_tokens / sec_kv:5.1f} tokens/s  |  "
          f"first token {t_kv[0] * 1000:.0f} ms, last token {t_kv[-1] * 1000:.0f} ms")
    print(f"speed-up : {sec_no / sec_kv:.1f}x")
    print(f"cache size for {cached_tokens} tokens: {cache_mb:.1f} MB  "
          f"(2 x {n_layers} layers x {d} dims x 4 bytes = {per_token_kb:.0f} KB per token)")
    print(f"full 1,024-token context would need {per_token_kb * 1024 / 1024:.0f} MB of cache")
    print(f"peak RAM of this process: {ram.peak_gb:.2f} GB")

    print("\ntext (identical for both):")
    print(token_ids_to_text(out_kv, tok)[:600])

    stem = f"kv_benchmark_{args.model}"
    plot(t_no, t_kv, prompt_len, args.model, ROOT / "logs" / f"{stem}_steps.png")
    (ROOT / "logs" / f"{stem}.json").write_text(json.dumps({
        "model": args.model, "prompt_tokens": prompt_len, "new_tokens": args.new_tokens, "identical": same,
        "seconds_no_cache": sec_no, "seconds_kv": sec_kv, "speedup": sec_no / sec_kv,
        "median_ms_no_cache": statistics.median(t_no) * 1000, "median_ms_kv": statistics.median(t_kv) * 1000,
        "cache_mb": cache_mb, "cache_kb_per_token": per_token_kb, "peak_ram_gb": ram.peak_gb,
        "step_ms_no_cache": [round(t * 1000, 2) for t in t_no], "step_ms_kv": [round(t * 1000, 2) for t in t_kv],
    }, indent=1), encoding="utf-8")
    print(f"\nchart -> logs/{stem}_steps.png")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", choices=MODELS, default="124M")
    p.add_argument("--new_tokens", type=int, default=500)
    p.add_argument("--prompt", default="Every effort moves you")
    a = p.parse_args()
    with RunLog(f"kv_benchmark_{a.model}"):
        main(a)
