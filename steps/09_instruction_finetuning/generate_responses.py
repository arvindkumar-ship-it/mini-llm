"""
Let the instruction-tuned model answer all 110 test instructions (never seen in training).

Needs models/gpt2_355M_instruct.pth (finetune_instructions.py).

Run:  python steps/09_instruction_finetuning/generate_responses.py
Log:  logs/instruct_generate.txt  (+ instruct_test_responses.json: instruction, input, expected output, model_response)
"""
import json
import sys
import time
from pathlib import Path

import tiktoken
import torch
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from llm.generation import generate
from llm.gpt2_weights import gpt2_config
from llm.instruction import download_and_load_file, extract_response, format_input, split_data
from llm.model import GPTModel
from llm.paths import DATA_DIR, MODELS_DIR
from llm.runlog import RunLog
from llm.training import text_to_token_ids, token_ids_to_text

OUT = ROOT / "logs" / "instruct_test_responses.json"


def main():
    tok = tiktoken.get_encoding("gpt2")
    _, test, _ = split_data(download_and_load_file(str(DATA_DIR / "instruction-data.json")))
    model = GPTModel(gpt2_config("gpt2-medium (355M)"))
    model.load_state_dict(torch.load(MODELS_DIR / "gpt2_355M_instruct.pth", map_location="cpu", weights_only=True))
    model.eval()
    torch.manual_seed(123)

    start = time.time()
    for entry in tqdm(test, desc="answering test set", file=sys.stdout, mininterval=10):
        prompt = format_input(entry)
        ids = generate(model=model, idx=text_to_token_ids(prompt, tok), max_new_tokens=256,
                       context_size=1024, eos_id=50256)
        entry["model_response"] = extract_response(token_ids_to_text(ids, tok), prompt)
    print(f"\n{len(test)} answers in {(time.time() - start) / 60:.1f} min -> logs/{OUT.name}")
    OUT.write_text(json.dumps(test, indent=2, ensure_ascii=False), encoding="utf-8")

    for entry in test[:3]:
        print("\n" + format_input(entry).split("### Instruction:\n")[1])
        print(f"  expected: {entry['output']}")
        print(f"  model   : {entry['model_response']}")


if __name__ == "__main__":
    with RunLog("instruct_generate"):
        main()
