"""
Step 6 - Top-k sampling and temperature scaling in a generate() function.

Run:  python steps/06_generation/generate.py                     (temperature 1.4)
      python steps/06_generation/generate.py --temperature 0.1   (experiment C)
      (run step 5 first so it generates with your trained model)
"""
import argparse
import sys
from pathlib import Path

import tiktoken
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from llm.model import GPTModel
from llm.paths import MODELS_DIR
from llm.training import text_to_token_ids, token_ids_to_text

vocab = {"closer": 0, "every": 1, "effort": 2, "forward": 3, "inches": 4,
         "moves": 5, "pizza": 6, "toward": 7, "you": 8}
next_token_logits = torch.tensor([4.51, 0.89, -1.90, 6.75, 1.63, -1.62, -1.89, 6.28, 1.79])

# ---- 1. Top-k: keep the k highest logits, mask the rest with -inf ----
top_k = 3
top_logits, top_pos = torch.topk(next_token_logits, top_k)
print("Top logits:", top_logits)
print("Top positions:", top_pos)

new_logits = torch.where(
    condition=next_token_logits < top_logits[-1],      # below the k-th largest?
    input=torch.tensor(float("-inf")),
    other=next_token_logits,
)
print("Masked logits:", new_logits)
topk_probas = torch.softmax(new_logits, dim=0)
print("Top-k probabilities:", topk_probas)              # only 3 non-zero


# ---- 2. generate(): top-k + temperature + optional early stop at end-of-text ----
def generate(model, idx, max_new_tokens, context_size, temperature=0.0, top_k=None, eos_id=None):
    for _ in range(max_new_tokens):
        idx_cond = idx[:, -context_size:]
        with torch.no_grad():
            logits = model(idx_cond)
        logits = logits[:, -1, :]

        if top_k is not None:                           # filter with top-k
            top_logits, _ = torch.topk(logits, top_k)
            min_val = top_logits[:, -1]
            logits = torch.where(logits < min_val, torch.tensor(float("-inf")).to(logits.device), logits)

        if temperature > 0.0:                           # temperature scaling + sampling
            logits = logits / temperature
            probs = torch.softmax(logits, dim=-1)
            idx_next = torch.multinomial(probs, num_samples=1)
        else:                                           # greedy
            idx_next = torch.argmax(logits, dim=-1, keepdim=True)

        if eos_id is not None and idx_next == eos_id:
            break
        idx = torch.cat((idx, idx_next), dim=1)
    return idx


# ---- 3. Test it on the GPT model ----
parser = argparse.ArgumentParser()
parser.add_argument("--temperature", type=float, default=1.4)
parser.add_argument("--top_k", type=int, default=25)
args = parser.parse_args()
GPT_CONFIG_124M = {"vocab_size": 50257, "context_length": 256, "emb_dim": 768,
                   "n_heads": 12, "n_layers": 12, "drop_rate": 0.1, "qkv_bias": False}
tokenizer = tiktoken.get_encoding("gpt2")
model = GPTModel(GPT_CONFIG_124M)
ckpt = MODELS_DIR / "mini_gpt_verdict.pth"
if ckpt.exists():
    model.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True)["model_state_dict"])
    print("\nLoaded trained model from step 5")
else:
    print("\n(no trained model found, run step 5 first -> untrained model, output will be random)")
model.eval()

torch.manual_seed(123)
token_ids = generate(model=model, idx=text_to_token_ids("Every effort moves you", tokenizer),
                     max_new_tokens=15, context_size=GPT_CONFIG_124M["context_length"],
                     top_k=args.top_k, temperature=args.temperature)
print("Output text:\n", token_ids_to_text(token_ids, tokenizer))
