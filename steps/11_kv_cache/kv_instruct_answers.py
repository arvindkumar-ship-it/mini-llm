"""
Part 6, real workload: answer the same 110 test instructions as step 9 with the step 9 model,
but with the KV cache, and check every answer against the ones step 9 saved.

If the cache is correct, all 110 answers must come out word for word the same, only faster.

Run:  python steps/11_kv_cache/kv_instruct_answers.py
Needs models/gpt2_355M_instruct.pth (step 9) and logs/instruct_test_responses.json (step 9).
Log:  logs/kv_instruct_answers.txt  (+ kv_instruct_answers.json)
"""
import json
import re
import sys
import time
from pathlib import Path

import tiktoken
import torch
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from llm.gpt2_weights import gpt2_config
from llm.instruction import extract_response, format_input
from llm.kv_cache import GPTModelKV, generate_kv
from llm.memwatch import PeakRAM, free_ram_gb
from llm.paths import MODELS_DIR
from llm.runlog import RunLog
from llm.training import text_to_token_ids, token_ids_to_text

LOGS = ROOT / "logs"


def main():
    old = json.loads((LOGS / "instruct_test_responses.json").read_text(encoding="utf-8"))
    m = re.search(r"answers in ([\d.]+) min", (LOGS / "instruct_generate.txt").read_text(encoding="utf-8"))
    old_min = float(m.group(1)) if m else None
    print(f"free RAM before start: {free_ram_gb():.1f} GB")
    print(f"step 9 answered these {len(old)} instructions in {old_min} min without a cache (logs/instruct_generate.txt)")

    tok = tiktoken.get_encoding("gpt2")
    with PeakRAM() as ram:
        model = GPTModelKV(gpt2_config("gpt2-medium (355M)"))
        model.load_state_dict(torch.load(MODELS_DIR / "gpt2_355M_instruct.pth", map_location="cpu", weights_only=True, mmap=True))
        model.eval()

        same, diff, new_tokens = 0, [], 0
        start = time.time()
        for entry in tqdm(old, desc="answering with KV cache", file=sys.stdout, mininterval=10):
            prompt = format_input(entry)
            idx = text_to_token_ids(prompt, tok)
            out = generate_kv(model, idx, max_new_tokens=256, eos_id=50256)   # same settings as step 9
            new_tokens += out.shape[1] - idx.shape[1]
            answer = extract_response(token_ids_to_text(out, tok), prompt)
            if answer == entry["model_response"]:
                same += 1
            else:
                diff.append({"instruction": entry["instruction"], "step9": entry["model_response"], "kv": answer})
        minutes = (time.time() - start) / 60

    print(f"\n{len(old)} answers in {minutes:.1f} min with the KV cache  |  {new_tokens:,} tokens generated  |  "
          f"{new_tokens / (minutes * 60):.1f} tokens/s")
    if old_min:
        print(f"step 9 without cache: {old_min} min  ->  {old_min / minutes:.1f}x faster "
              f"(different day, same laptop: a rough comparison)")
    print(f"identical to step 9's saved answers: {same} / {len(old)}")
    for d in diff[:5]:
        print(f"\n  DIFFERENT: {d['instruction']}\n    step 9: {d['step9']!r}\n    KV    : {d['kv']!r}")
    print(f"peak RAM of this process: {ram.peak_gb:.2f} GB")

    (LOGS / "kv_instruct_answers.json").write_text(json.dumps({
        "answers": len(old), "identical": same, "minutes_kv": minutes, "minutes_step9_no_cache": old_min,
        "tokens_generated": new_tokens, "peak_ram_gb": ram.peak_gb, "different": diff,
    }, indent=1, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    with RunLog("kv_instruct_answers"):
        main()
