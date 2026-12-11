"""
Hugging Face Space: chat with Qwen3-0.6B running on MY Llama-style implementation (llm/qwen3.py),
not on the transformers library. Weights come from the Hub (Qwen/Qwen3-0.6B, Apache 2.0).
Source: https://github.com/arvindkumar-ship-it/mini-llm (step 12 builds the model, step 15 deploys it)
"""
import time
from pathlib import Path

import gradio as gr
import torch
from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer

from llm.qwen3 import load_qwen3

REPO = "Qwen/Qwen3-0.6B"
MAX_NEW = 256

torch.set_num_threads(max(1, torch.get_num_threads()))
files = {f: hf_hub_download(REPO, f) for f in ["config.json", "tokenizer.json", "model.safetensors"]}
MODEL_DIR = Path(files["config.json"]).parent
t0 = time.time()
model, cfg, n_tensors = load_qwen3(MODEL_DIR)
LOAD_S = time.time() - t0
tok = Tokenizer.from_file(files["tokenizer.json"])
EOS = {tok.token_to_id("<|im_end|>"), tok.token_to_id("<|endoftext|>")}
print(f"loaded {n_tensors} tensors in {LOAD_S:.1f} s, {sum(p.numel() for p in model.parameters()):,} params")


def _text(content):
    if isinstance(content, str):
        return content
    if isinstance(content, list):                    # newer Gradio: list of parts
        return " ".join(p.get("text", "") for p in content if isinstance(p, dict))
    return str(content)


def build_prompt(message, history):
    parts = []
    for turn in history[-6:]:                         # last few turns keep the prompt short on a CPU
        role = turn["role"] if isinstance(turn, dict) else None
        if role in ("user", "assistant"):
            text = _text(turn["content"]).split("\n\n_")[0]   # drop the speed footer from old answers
            parts.append(f"<|im_start|>{role}\n{text}<|im_end|>\n")
    parts.append(f"<|im_start|>user\n{message}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")
    return "".join(parts)


@torch.no_grad()
def respond(message, history):
    ids = tok.encode(build_prompt(message, history)).ids[-3000:]
    model.reset_cache()
    t = time.time()
    logits = model(torch.tensor([ids]), use_cache=True)[:, -1]
    out = []
    for _ in range(MAX_NEW):
        nxt = int(logits.argmax(dim=-1))
        if nxt in EOS:
            break
        out.append(nxt)
        if len(out) % 4 == 0:
            yield tok.decode(out)
        logits = model(torch.tensor([[nxt]]), use_cache=True)[:, -1]
    sec = time.time() - t
    model.reset_cache()
    yield (tok.decode(out) + f"\n\n_{len(out)} tokens in {sec:.1f} s ({len(out) / max(sec, 1e-6):.1f} tokens/s), "
           f"prompt {len(ids)} tokens, greedy, my own Qwen3 code on a free CPU_")


demo = gr.ChatInterface(
    respond,
    title="Qwen3-0.6B on my own Llama-style code",
    description=("RMSNorm, RoPE, SwiGLU, grouped-query attention and a KV cache written from scratch in PyTorch; "
                 "the weights are Qwen's. Runs on a free 2-vCPU Space, so expect a few tokens per second. "
                 "[Code](https://github.com/arvindkumar-ship-it/mini-llm)"),
    examples=["Name the author of 'Pride and Prejudice'.",
              "Rewrite the sentence using a simile: The car is very fast.",
              "A shop sells pens at 12 rupees each. How much do 7 pens cost?",
              "In one sentence, what is a KV cache?"],
)

if __name__ == "__main__":
    demo.launch()
