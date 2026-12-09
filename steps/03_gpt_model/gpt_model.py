"""
Step 3 - The complete GPT-2 model + parameter and memory calculations.

Run:  python steps/03_gpt_model/gpt_model.py
"""
import sys
from pathlib import Path

import tiktoken
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from llm.model import LayerNorm, TransformerBlock, GPT_CONFIG_124M


class GPTModel(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.tok_emb = nn.Embedding(cfg["vocab_size"], cfg["emb_dim"])
        self.pos_emb = nn.Embedding(cfg["context_length"], cfg["emb_dim"])
        self.drop_emb = nn.Dropout(cfg["drop_rate"])
        self.trf_blocks = nn.Sequential(*[TransformerBlock(cfg) for _ in range(cfg["n_layers"])])
        self.final_norm = LayerNorm(cfg["emb_dim"])
        self.out_head = nn.Linear(cfg["emb_dim"], cfg["vocab_size"], bias=False)

    def forward(self, in_idx):
        batch_size, seq_len = in_idx.shape
        tok_embeds = self.tok_emb(in_idx)
        pos_embeds = self.pos_emb(torch.arange(seq_len, device=in_idx.device))
        x = tok_embeds + pos_embeds
        x = self.drop_emb(x)
        x = self.trf_blocks(x)
        x = self.final_norm(x)
        return self.out_head(x)


tokenizer = tiktoken.get_encoding("gpt2")
batch = torch.stack([torch.tensor(tokenizer.encode("Every effort moves you")),
                     torch.tensor(tokenizer.encode("Every day holds a"))], dim=0)

torch.manual_seed(123)
model = GPTModel(GPT_CONFIG_124M)
out = model(batch)
print("Input batch:\n", batch)
print("Output shape:", out.shape)          # (2, 4, 50257)

# ---- Parameter count ----
total_params = sum(p.numel() for p in model.parameters())
print(f"\nTotal number of parameters: {total_params:,}")          # 163,009,536
print("Token embedding layer shape:", model.tok_emb.weight.shape)
print("Output layer shape:", model.out_head.weight.shape)

# Why 163M and not 124M? GPT-2 uses WEIGHT TYING: the output head reuses the token embedding matrix.
total_params_gpt2 = total_params - sum(p.numel() for p in model.out_head.parameters())
print(f"Trainable params with weight tying: {total_params_gpt2:,}")  # 124,412,160

# ---- Memory: float32 = 4 bytes per parameter ----
total_size_mb = total_params * 4 / (1024 * 1024)
print(f"Total size of the model: {total_size_mb:.2f} MB")           # ~621.83 MB
