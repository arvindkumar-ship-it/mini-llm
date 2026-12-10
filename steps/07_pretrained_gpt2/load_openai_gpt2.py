"""
Load OpenAI's original GPT-2 small (124M) weights into my own GPTModel class.

Downloads OpenAI's TensorFlow checkpoint once (~500 MB, needs `pip install tensorflow`),
copies every array into the matching PyTorch parameter, and compares the same model with
random weights vs OpenAI's weights. Saves models/gpt2_124M.pth so later scripts don't need TensorFlow.

Run:  python steps/07_pretrained_gpt2/load_openai_gpt2.py
Log:  logs/load_openai_gpt2.txt
"""
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")

import tiktoken
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from llm.generation import generate
from llm.gpt2_weights import download_and_load_gpt2, gpt2_config, load_weights_into_gpt
from llm.model import GPTModel
from llm.paths import MODELS_DIR
from llm.runlog import RunLog
from llm.training import text_to_token_ids, token_ids_to_text

PROMPT = "Every effort moves you"
OUT = MODELS_DIR / "gpt2_124M.pth"


def sample(model, tok, **kw):
    torch.manual_seed(123)
    with torch.no_grad():
        ids = generate(model=model, idx=text_to_token_ids(PROMPT, tok), max_new_tokens=25,
                       context_size=1024, **kw)
    return token_ids_to_text(ids, tok).replace("\n", " ")


def main():
    t0 = time.time()
    settings, params = download_and_load_gpt2(model_size="124M", models_dir=str(MODELS_DIR / "gpt2"))
    print(f"read checkpoint in {time.time() - t0:.1f} s  |  hparams: {settings}")
    print(f"keys: {list(params)}  |  blocks: {len(params['blocks'])}  |  wte {params['wte'].shape}  "
          f"wpe {params['wpe'].shape}  |  c_attn.w {params['blocks'][0]['attn']['c_attn']['w'].shape}")

    cfg = gpt2_config("gpt2-small (124M)")          # context 1024, qkv_bias=True
    torch.manual_seed(123)
    gpt = GPTModel(cfg)
    gpt.eval()
    tok = tiktoken.get_encoding("gpt2")
    print(f"\nconfig: {cfg}")
    print(f"random weights   : {sample(gpt, tok)}")

    load_weights_into_gpt(gpt, params)
    total = sum(p.numel() for p in gpt.parameters())
    tied = torch.equal(gpt.out_head.weight, gpt.tok_emb.weight)
    print(f"OpenAI weights   : {sample(gpt, tok)}")
    print(f"top_k=50, T=1.5  : {sample(gpt, tok, top_k=50, temperature=1.5)}")
    print(f"\nparameters: {total:,}  |  out_head == tok_emb: {tied}  |  "
          f"unique: {total - gpt.out_head.weight.numel():,}")

    torch.save(gpt.state_dict(), OUT)
    print(f"saved {OUT.name} ({OUT.stat().st_size / 2**20:,.1f} MB)")


if __name__ == "__main__":
    with RunLog("load_openai_gpt2"):
        main()
