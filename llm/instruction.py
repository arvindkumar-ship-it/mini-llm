"""
Instruction fine-tuning: teach GPT-2 to follow instructions.

  1. 1,100 instruction/input/output examples -> Alpaca prompt format
  2. Batch with a custom collate fn: pad with 50256, mask extra padding in targets with -100
  3. Start from pretrained GPT-2 medium (355M), train with the normal next-token loss
  4. Generate responses on the test set and score them 0-100 with Llama 3 via Ollama
"""
import json
import os
import urllib.request

import torch
from torch.utils.data import Dataset

INSTRUCTION_DATA_URL = (
    "https://raw.githubusercontent.com/rasbt/LLMs-from-scratch/main/ch07/01_main-chapter-code/instruction-data.json"
)


def download_and_load_file(file_path, url=INSTRUCTION_DATA_URL):
    if not os.path.exists(file_path):
        with urllib.request.urlopen(url) as response:
            text_data = response.read().decode("utf-8")
        with open(file_path, "w", encoding="utf-8") as f:
            f.write(text_data)
    with open(file_path, "r", encoding="utf-8") as f:
        return json.load(f)


def format_input(entry):
    """Alpaca prompt format (Stanford Alpaca). The '### Input' section is skipped when empty."""
    instruction_text = (
        f"Below is an instruction that describes a task. "
        f"Write a response that appropriately completes the request."
        f"\n\n### Instruction:\n{entry['instruction']}"
    )
    input_text = f"\n\n### Input:\n{entry['input']}" if entry["input"] else ""
    return instruction_text + input_text


def split_data(data, train_frac=0.85, test_frac=0.10):
    train_portion = int(len(data) * train_frac)
    test_portion = int(len(data) * test_frac)
    train_data = data[:train_portion]
    test_data = data[train_portion:train_portion + test_portion]
    val_data = data[train_portion + test_portion:]
    return train_data, test_data, val_data


class InstructionDataset(Dataset):
    def __init__(self, data, tokenizer):
        self.data = data
        self.encoded_texts = []
        for entry in data:
            full_text = format_input(entry) + f"\n\n### Response:\n{entry['output']}"
            self.encoded_texts.append(tokenizer.encode(full_text))

    def __getitem__(self, index):
        return self.encoded_texts[index]

    def __len__(self):
        return len(self.data)


def custom_collate_fn(batch, pad_token_id=50256, ignore_index=-100, allowed_max_length=None, device="cpu"):
    """Pad to the longest item IN THIS BATCH (not the whole dataset), build shifted targets,
    and replace all padding in targets except the first <|endoftext|> with -100 so the loss ignores it."""
    batch_max_length = max(len(item) + 1 for item in batch)
    inputs_lst, targets_lst = [], []

    for item in batch:
        new_item = item.copy()
        new_item += [pad_token_id]                       # one <|endoftext|> marks the end of the response
        padded = new_item + [pad_token_id] * (batch_max_length - len(new_item))
        inputs = torch.tensor(padded[:-1])
        targets = torch.tensor(padded[1:])               # shift by 1

        mask = targets == pad_token_id
        indices = torch.nonzero(mask).squeeze()
        if indices.numel() > 1:
            targets[indices[1:]] = ignore_index          # keep the first end-token, ignore the rest

        if allowed_max_length is not None:
            inputs = inputs[:allowed_max_length]
            targets = targets[:allowed_max_length]

        inputs_lst.append(inputs)
        targets_lst.append(targets)

    return torch.stack(inputs_lst).to(device), torch.stack(targets_lst).to(device)


def extract_response(generated_text, input_text):
    return generated_text[len(input_text):].replace("### Response:", "").strip()


# ---------------- evaluation with a bigger LLM (Llama 3 via Ollama) ----------------

def check_if_running(process_name="ollama"):
    import psutil
    return any(process_name in (p.info["name"] or "") for p in psutil.process_iter(["name"]))


def query_model(prompt, model="llama3", url="http://localhost:11434/api/chat"):
    data = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "options": {"seed": 123, "temperature": 0, "num_ctx": 2048},   # deterministic
    }
    payload = json.dumps(data).encode("utf-8")
    request = urllib.request.Request(url, data=payload, method="POST")
    request.add_header("Content-Type", "application/json")

    response_data = ""
    with urllib.request.urlopen(request) as response:
        for line in response:
            line = line.decode("utf-8").strip()
            if not line:
                continue
            response_json = json.loads(line)
            response_data += response_json["message"]["content"]
    return response_data


def generate_model_scores(json_data, json_key="model_response", model="llama3"):
    from tqdm import tqdm

    scores = []
    for entry in tqdm(json_data, desc="Scoring entries"):
        prompt = (
            f"Given the input `{format_input(entry)}` "
            f"and correct output `{entry['output']}`, "
            f"score the model response `{entry[json_key]}`"
            f" on a scale from 0 to 100, where 100 is the best score. "
            f"Respond with the integer number only."
        )
        score = query_model(prompt, model)
        try:
            scores.append(int(score))
        except ValueError:
            print(f"Could not convert score: {score}")
    return scores
