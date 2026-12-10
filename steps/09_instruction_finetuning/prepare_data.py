"""
Instruction data: 1,100 (instruction, input, output) examples -> Alpaca prompt format -> 85/10/5 split.

Shows one formatted example, the split sizes, token lengths, and what the collate function does
to a tiny batch (padding with <|endoftext|> and -100 masking in the targets).

Run:  python steps/09_instruction_finetuning/prepare_data.py
Log:  logs/instruct_prepare_data.txt
"""
import sys
from pathlib import Path

import tiktoken
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from llm.instruction import custom_collate_fn, download_and_load_file, format_input, split_data
from llm.paths import DATA_DIR
from llm.runlog import RunLog


def main():
    data = download_and_load_file(str(DATA_DIR / "instruction-data.json"))
    train, test, val = split_data(data)
    print(f"{len(data):,} examples  |  train {len(train)}  test {len(test)}  validation {len(val)}")
    with_input = sum(1 for e in data if e["input"])
    print(f"with an '### Input' part: {with_input}  |  instruction only: {len(data) - with_input}")

    entry = data[50]
    print("\none training example as the model sees it:\n" + "-" * 60)
    print(format_input(entry) + f"\n\n### Response:\n{entry['output']}")
    print("-" * 60)

    tok = tiktoken.get_encoding("gpt2")
    lens = sorted(len(tok.encode(format_input(e) + f"\n\n### Response:\n{e['output']}")) for e in train)
    print(f"\ntokens per training example: min {lens[0]}, median {lens[len(lens) // 2]}, max {lens[-1]}")

    print("\ncollate on a toy batch [[0,1,2,3,4], [5,6], [7,8,9]]:")
    x, y = custom_collate_fn([[0, 1, 2, 3, 4], [5, 6], [7, 8, 9]])
    torch.set_printoptions(linewidth=120)
    print("inputs:\n", x)
    print("targets (shifted by one; extra padding = -100, ignored by the loss):\n", y)


if __name__ == "__main__":
    with RunLog("instruct_prepare_data"):
        main()
