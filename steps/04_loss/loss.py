"""
Step 4 - Cross-entropy loss and perplexity of the untrained model, step by step.

Run:  python steps/04_loss/loss.py
"""
import sys
from pathlib import Path

import tiktoken
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from llm.model import GPTModel
from llm.training import text_to_token_ids, token_ids_to_text

GPT_CONFIG_124M = {"vocab_size": 50257, "context_length": 256,   # shorter context -> cheaper to train
                   "emb_dim": 768, "n_heads": 12, "n_layers": 12, "drop_rate": 0.1, "qkv_bias": False}

torch.manual_seed(123)
model = GPTModel(GPT_CONFIG_124M)
model.eval()
tokenizer = tiktoken.get_encoding("gpt2")

# ---- 1. Inputs and targets (targets = inputs shifted by one) ----
inputs = torch.tensor([[16833, 3626, 6100],    # "every effort moves"
                       [40, 1107, 588]])       # "I really like"
targets = torch.tensor([[3626, 6100, 345],     # " effort moves you"
                        [1107, 588, 11311]])   # " really like chocolate"

# ---- 2. Model outputs -> probabilities -> predicted tokens ----
with torch.no_grad():
    logits = model(inputs)
probas = torch.softmax(logits, dim=-1)
print("probas.shape:", probas.shape)          # (2, 3, 50257)
token_ids = torch.argmax(probas, dim=-1, keepdim=True)
print("Targets batch 1 :", token_ids_to_text(targets[0], tokenizer))
print("Outputs batch 1 :", token_ids_to_text(token_ids[0].flatten(), tokenizer))

# ---- 3. Probability the model gives to the CORRECT target tokens ----
text_idx = 0
target_probas_1 = probas[text_idx, [0, 1, 2], targets[text_idx]]
text_idx = 1
target_probas_2 = probas[text_idx, [0, 1, 2], targets[text_idx]]
print("\nText 1 target probs:", target_probas_1)   # ~1/50257 -> untrained
print("Text 2 target probs:", target_probas_2)

# ---- 4. Cross-entropy by hand: log -> mean -> negative ----
log_probas = torch.log(torch.cat((target_probas_1, target_probas_2)))
print("log probs:", log_probas)
avg_log_probas = torch.mean(log_probas)
print("avg log prob:", avg_log_probas)
neg_avg_log_probas = avg_log_probas * -1
print("negative avg log prob (= cross-entropy loss):", neg_avg_log_probas)
# Training goal: push avg log prob towards 0 (prob -> 1), i.e. loss -> 0.

# ---- 5. Same thing with PyTorch's cross_entropy ----
logits_flat = logits.flatten(0, 1)            # (6, 50257)
targets_flat = targets.flatten()              # (6,)
loss = torch.nn.functional.cross_entropy(logits_flat, targets_flat)
print("\ntorch cross_entropy:", loss)

# ---- 6. Perplexity = exp(loss) ----
perplexity = torch.exp(loss)
print("perplexity:", perplexity)   # ~ vocab size -> model is unsure among ~all 50k tokens
