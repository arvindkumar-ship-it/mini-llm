"""
Part 10: a public web app for Qwen3-0.6B running on MY Llama-style code (llm/qwen3.py),
hosted free on Streamlit Community Cloud straight from this GitHub repo.

The free tier allows about 2.7 GB of RAM, so the weights stay in bfloat16 (1.2 GB) instead of float32 (2.4 GB).
Weights are downloaded from the Hugging Face Hub on first start (Qwen/Qwen3-0.6B, Apache 2.0).

Local test:  streamlit run steps/15_deploy/streamlit_app.py      (needs: pip install streamlit huggingface_hub)
"""
import sys
import threading
import time
from pathlib import Path

import streamlit as st
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from llm.qwen3 import load_qwen3

REPO = "Qwen/Qwen3-0.6B"
MAX_NEW = 200
st.set_page_config(page_title="Qwen3 on my own code", page_icon="🧩")


@st.cache_resource(show_spinner="Downloading 1.4 GB of weights and loading them into my code (first visit only)...")
def load():
    from huggingface_hub import hf_hub_download
    from tokenizers import Tokenizer

    files = {f: hf_hub_download(REPO, f) for f in ["config.json", "tokenizer.json", "model.safetensors"]}
    t0 = time.time()
    model, cfg, n = load_qwen3(Path(files["config.json"]).parent, dtype=torch.bfloat16)
    tok = Tokenizer.from_file(files["tokenizer.json"])
    eos = {tok.token_to_id("<|im_end|>"), tok.token_to_id("<|endoftext|>")}
    return model, tok, eos, time.time() - t0, sum(p.numel() for p in model.parameters()), threading.Lock()


def prompt_ids(tok, history):
    text = "".join(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in history[-6:])
    text += "<|im_start|>assistant\n<think>\n\n</think>\n\n"
    return tok.encode(text).ids[-2000:]


@torch.no_grad()
def stream(model, tok, eos, ids, stats):
    model.reset_cache()
    t = time.time()
    logits = model(torch.tensor([ids]), use_cache=True)[:, -1]
    out, shown = [], ""
    for _ in range(MAX_NEW):
        nxt = int(logits.argmax(dim=-1))
        if nxt in eos:
            break
        out.append(nxt)
        text = tok.decode(out)
        if len(text) > len(shown):
            yield text[len(shown):]
            shown = text
        logits = model(torch.tensor([[nxt]]), use_cache=True)[:, -1]
    model.reset_cache()
    stats.update(tokens=len(out), seconds=time.time() - t, prompt=len(ids))


model, tok, eos, load_s, n_params, lock = load()

st.title("Qwen3-0.6B on my own code")
st.caption(f"RMSNorm, RoPE, SwiGLU, grouped-query attention and a KV cache written from scratch in PyTorch "
           f"([code](https://github.com/arvindkumar-ship-it/mini-llm)); the weights are Qwen's. "
           f"{n_params:,} parameters in bfloat16, loaded in {load_s:.1f} s. Free 2-core server, greedy decoding.")

if "history" not in st.session_state:
    st.session_state.history = []
for m in st.session_state.history:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])

question = st.chat_input("Ask something short, e.g. Name the author of 'Pride and Prejudice'.")
if question:
    st.session_state.history.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        stats = {}
        with lock:                                         # one KV cache, so one answer at a time
            answer = st.write_stream(stream(model, tok, eos, prompt_ids(tok, st.session_state.history), stats))
        st.caption(f"{stats['tokens']} tokens in {stats['seconds']:.1f} s "
                   f"({stats['tokens'] / max(stats['seconds'], 1e-6):.1f} tokens/s), prompt {stats['prompt']} tokens")
    st.session_state.history.append({"role": "assistant", "content": answer})
