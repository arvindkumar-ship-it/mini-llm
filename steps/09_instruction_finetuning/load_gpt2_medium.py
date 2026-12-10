"""
Download OpenAI's GPT-2 medium (355M) once, load it into my GPTModel, save it as models/gpt2_355M.pth,
and ask it a few instructions BEFORE any instruction fine-tuning.

The download is ~1.4 GB from OpenAI's server (TensorFlow checkpoint; needs `pip install tensorflow`).

Run:  python steps/09_instruction_finetuning/load_gpt2_medium.py
Log:  logs/instruct_load_gpt2_medium.txt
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
from llm.instruction import download_and_load_file, extract_response, format_input, split_data
from llm.model import GPTModel
from llm.paths import DATA_DIR, MODELS_DIR
from llm.runlog import RunLog
from llm.training import text_to_token_ids, token_ids_to_text

OUT = MODELS_DIR / "gpt2_355M.pth"


def answer(model, tok, entry, max_new_tokens=60):
    prompt = format_input(entry)
    with torch.no_grad():
        ids = generate(model=model, idx=text_to_token_ids(prompt, tok), max_new_tokens=max_new_tokens,
                       context_size=1024, eos_id=50256)
    return extract_response(token_ids_to_text(ids, tok), prompt)


def main():
    t0 = time.time()
    settings, params = download_and_load_gpt2(model_size="355M", models_dir=str(MODELS_DIR / "gpt2"))
    print(f"downloaded/read in {(time.time() - t0) / 60:.1f} min  |  hparams: {settings}")

    cfg = gpt2_config("gpt2-medium (355M)")
    torch.manual_seed(123)
    model = GPTModel(cfg)
    load_weights_into_gpt(model, params)
    model.eval()
    total = sum(p.numel() for p in model.parameters())
    print(f"config: {cfg}")
    print(f"parameters: {total:,}  |  unique (tied output head): {total - model.out_head.weight.numel():,}")
    torch.save(model.state_dict(), OUT)
    print(f"saved {OUT.name} ({OUT.stat().st_size / 2**20:,.0f} MB)")

    tok = tiktoken.get_encoding("gpt2")
    _, _, val = split_data(download_and_load_file(str(DATA_DIR / "instruction-data.json")))
    print("\nBEFORE instruction fine-tuning (greedy, up to 60 tokens):")
    for entry in val[:3]:
        print("\n" + format_input(entry).split("### Instruction:\n")[1])
        print(f"  expected : {entry['output']}")
        print(f"  GPT-2 355M: {answer(model, tok, entry)!r}")


if __name__ == "__main__":
    with RunLog("instruct_load_gpt2_medium"):
        main()
