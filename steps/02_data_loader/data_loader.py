"""
Step 2 - Input/target pairs with a sliding window and a PyTorch DataLoader.

Run:  python steps/02_data_loader/data_loader.py
"""
import sys
from pathlib import Path

import tiktoken
import torch
from torch.utils.data import Dataset, DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from llm.paths import read_verdict

raw_text = read_verdict()
tokenizer = tiktoken.get_encoding("gpt2")
enc_text = tokenizer.encode(raw_text)
print("Total tokens with BPE:", len(enc_text))

# ---- 1. What are input-target pairs? ----
enc_sample = enc_text[50:]
context_size = 4                     # how many tokens the model sees at once
x = enc_sample[:context_size]
y = enc_sample[1:context_size + 1]   # target = input shifted by 1
print(f"x: {x}\ny:      {y}")

# One input chunk of 4 tokens actually contains 4 prediction tasks:
for i in range(1, context_size + 1):
    context = enc_sample[:i]
    desired = enc_sample[i]
    print(tokenizer.decode(context), "---->", tokenizer.decode([desired]))


# ---- 2. Dataset + DataLoader (sliding window) ----
class GPTDatasetV1(Dataset):
    def __init__(self, txt, tokenizer, max_length, stride):
        self.input_ids = []
        self.target_ids = []
        token_ids = tokenizer.encode(txt, allowed_special={"<|endoftext|>"})
        for i in range(0, len(token_ids) - max_length, stride):
            input_chunk = token_ids[i:i + max_length]
            target_chunk = token_ids[i + 1:i + max_length + 1]
            self.input_ids.append(torch.tensor(input_chunk))
            self.target_ids.append(torch.tensor(target_chunk))

    def __len__(self):
        return len(self.input_ids)

    def __getitem__(self, idx):
        return self.input_ids[idx], self.target_ids[idx]


def create_dataloader_v1(txt, batch_size=4, max_length=256, stride=128,
                         shuffle=True, drop_last=True, num_workers=0):
    tokenizer = tiktoken.get_encoding("gpt2")
    dataset = GPTDatasetV1(txt, tokenizer, max_length, stride)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle,
                      drop_last=drop_last, num_workers=num_workers)


# batch_size=1, context=4, stride=1 -> windows overlap by 3 tokens
dataloader = create_dataloader_v1(raw_text, batch_size=1, max_length=4, stride=1, shuffle=False)
data_iter = iter(dataloader)
print("\nbatch 1:", next(data_iter))
print("batch 2:", next(data_iter))   # shifted by stride=1

# ---- 3. Bigger batch + stride == max_length (no overlap -> less overfitting) ----
dataloader = create_dataloader_v1(raw_text, batch_size=8, max_length=4, stride=4, shuffle=False)
inputs, targets = next(iter(dataloader))
print("\nInputs:\n", inputs)
print("Targets:\n", targets)
