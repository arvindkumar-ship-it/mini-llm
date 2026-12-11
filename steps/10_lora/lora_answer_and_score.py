"""
Part 5, run 3: the LoRA model answers the same 110 test instructions as step 9, then Llama 3 grades them.

Before generating, every LoRA update is merged into its Linear layer (W + alpha*A*B), so generation runs on a
plain GPTModel at normal speed. The script checks that merging does not change the model's output.

Needs: models/gpt2_355M.pth, models/gpt2_355M_instruct_lora.pth (lora_instructions.py),
       Ollama running with llama3 pulled (as in step 9).

Run:  python steps/10_lora/lora_answer_and_score.py
Log:  logs/lora_answer_and_score.txt  (+ lora_test_responses.json, lora_scores.json)
RAM:  ~2 GB while generating; the model is freed before Llama 3 (~5 GB) starts grading.
Time: ~10 min generating + ~6 min grading.
"""
import gc
import json
import statistics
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
from llm.instruction import (check_if_running, download_and_load_file, extract_response, format_input,
                             generate_model_scores, split_data)
from llm.lora import add_lora, freeze, merge_lora
from llm.model import GPTModel
from llm.paths import DATA_DIR, MODELS_DIR
from llm.runlog import RunLog
from llm.training import text_to_token_ids, token_ids_to_text

RESPONSES = ROOT / "logs" / "lora_test_responses.json"
SCORES = ROOT / "logs" / "lora_scores.json"


def load_lora_model():
    cfg = json.loads((ROOT / "logs" / "lora_instruct.json").read_text(encoding="utf-8"))
    model = GPTModel(gpt2_config("gpt2-medium (355M)"))
    model.load_state_dict(torch.load(MODELS_DIR / "gpt2_355M.pth", map_location="cpu", weights_only=True))
    freeze(model)
    add_lora(model, rank=cfg["rank"], alpha=cfg["alpha"])
    lora = torch.load(MODELS_DIR / "gpt2_355M_instruct_lora.pth", map_location="cpu", weights_only=True)
    missing, unexpected = model.load_state_dict(lora, strict=False)
    assert not unexpected and all(".lora." not in k for k in missing), "LoRA weights did not load cleanly"
    print(f"loaded base 355M + {len(lora)} LoRA tensors (rank {cfg['rank']}, alpha {cfg['alpha']})")
    return model.eval()


def main():
    if not check_if_running("ollama"):
        raise RuntimeError("Ollama is not running: start the Ollama app first (needed for grading)")
    tok = tiktoken.get_encoding("gpt2")
    _, test, _ = split_data(download_and_load_file(str(DATA_DIR / "instruction-data.json")))

    model = load_lora_model()
    probe = text_to_token_ids(format_input(test[0]), tok)
    with torch.no_grad():
        before = model(probe)
    merge_lora(model)
    with torch.no_grad():
        after = model(probe)
    print(f"merge check: max difference in logits before/after merging = {(before - after).abs().max().item():.2e}")

    torch.manual_seed(123)
    start = time.time()
    for entry in tqdm(test, desc="answering test set", file=sys.stdout, mininterval=10):
        prompt = format_input(entry)
        ids = generate(model=model, idx=text_to_token_ids(prompt, tok), max_new_tokens=256,
                       context_size=1024, eos_id=50256)
        entry["model_response"] = extract_response(token_ids_to_text(ids, tok), prompt)
    print(f"\n{len(test)} answers in {(time.time() - start) / 60:.1f} min -> logs/{RESPONSES.name}")
    RESPONSES.write_text(json.dumps(test, indent=2, ensure_ascii=False), encoding="utf-8")
    for entry in test[:3]:
        print("\n" + format_input(entry).split("### Instruction:\n")[1])
        print(f"  expected: {entry['output']}")
        print(f"  LoRA    : {entry['model_response']}")

    del model                                             # free ~1.5 GB before Llama 3 loads
    gc.collect()

    print("\ngrading with llama3 (same prompt and settings as step 9)...")
    scores = generate_model_scores(test, "model_response", model="llama3")
    avg, med = sum(scores) / len(scores), statistics.median(scores)
    print(f"\njudge: llama3  |  scored {len(scores)} of {len(test)} answers")
    print(f"average score: {avg:.2f} / 100   |   median: {med:g}")
    for lo, hi in [(0, 20), (20, 40), (40, 60), (60, 80), (80, 101)]:
        n = sum(lo <= s < hi for s in scores)
        print(f"  {lo:>3}-{min(hi, 100):<3}: {n:>3}  {'#' * n}")
    old = json.loads((ROOT / "logs" / "instruct_scores.json").read_text(encoding="utf-8"))
    print(f"\nstep 9 (12 blocks unfrozen): average {old['average']:.2f}, median {statistics.median(old['scores']):g}")
    SCORES.write_text(json.dumps({"judge": "llama3", "scores": scores, "average": avg, "median": med}, indent=2),
                      encoding="utf-8")


if __name__ == "__main__":
    with RunLog("lora_answer_and_score"):
        main()
