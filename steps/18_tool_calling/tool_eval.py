"""
Part 13: tool calling with Qwen3-0.6B on my own code. Three tools (llm/tools.py): an exact calculator,
a letter counter, and search_notes (the BM25 retriever from step 17 over my NOTES.md files).

For each question: first the model answers alone; then it gets the tools, and my loop runs every
<tool_call> it writes, returns the result, and lets it continue (at most 3 calls).
Expected answers are computed by Python, not typed by hand.

Run:  python steps/18_tool_calling/tool_eval.py
Needs models/qwen3_0.6B (step 12).
Log:  logs/tool_eval.txt  (+ tool_eval.json)
"""
import json
import sys
import time
from pathlib import Path

import torch
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from llm.memwatch import PeakRAM, free_ram_gb
from llm.paths import MODELS_DIR
from llm.qwen3 import generate, load_qwen3
from llm.rag import BM25, chunk_markdown
from llm.runlog import RunLog
from llm.tools import calculator, count_letter, parse_tool_calls, run_tool, system_prompt

DIR = MODELS_DIR / "qwen3_0.6B"
MAX_CALLS = 3


def fmt(n):
    return [f"{n:,}", str(n)] if isinstance(n, int) else [f"{n:,.2f}", f"{n:.2f}", f"{n:,g}", f"{n:g}"]


QUESTIONS = [
    ("What is 48213 * 7129?", fmt(48213 * 7129)),
    ("What is 987654 divided by 321? Give 2 decimals.", fmt(round(987654 / 321, 2))),
    ("What is 17.5% of 2480, plus 333?", fmt(round(2480 * 0.175 + 333, 2)) + ["767"]),
    ("What is 2 to the power 20 minus 12345?", fmt(2 ** 20 - 12345)),
    ("How many times does the letter r appear in the word strawberry?", ["3", "three"]),
    ("How many letters s are in the word mississippi?", ["4", "four"]),
    ("What test accuracy did my LoRA spam classifier reach?", ["97.00", "97%"]),
    ("In my KV cache test, how many times faster was GPT-2 355M over 500 tokens?", ["9.7"]),
]


def correct(text, answers):
    t = text.lower()
    return any(a.lower() in t for a in answers)


def main():
    print(f"free RAM before start: {free_ram_gb():.1f} GB")
    chunks = []
    for p in sorted(ROOT.glob("steps/*/NOTES.md")):
        chunks += chunk_markdown(p.read_text(encoding="utf-8"), p.parent.name)
    index = BM25(chunks)

    def search_notes(query):
        return [f"({c['source']}) {c['text']}" for c, _ in index.search(query, k=3)]

    registry = {"calculator": calculator, "count_letter": count_letter, "search_notes": search_notes}
    tok = Tokenizer.from_file(str(DIR / "tokenizer.json"))
    eos = {tok.token_to_id("<|im_end|>"), tok.token_to_id("<|endoftext|>")}
    think_off = "<|im_start|>assistant\n<think>\n\n</think>\n\n"

    def complete(prompt, max_new=150):
        ids = torch.tensor([tok.encode(prompt).ids])
        out, _ = generate(model, ids, max_new, eos_ids=eos)
        return tok.decode(out).strip()

    rows = []
    with PeakRAM() as ram:
        model, _, _ = load_qwen3(DIR)
        t0 = time.time()
        for q, answers in QUESTIONS:
            plain = complete(f"<|im_start|>user\n{q} Answer briefly.<|im_end|>\n{think_off}", 120)

            prompt = system_prompt() + f"<|im_start|>user\n{q}<|im_end|>\n{think_off}"
            trace, final = [], ""
            for _ in range(MAX_CALLS + 1):
                reply = complete(prompt)
                calls = parse_tool_calls(reply)
                if not calls:
                    final = reply
                    break
                prompt += f"{reply}<|im_end|>\n"
                for name, args in calls:
                    result = run_tool(name, args, registry)
                    trace.append({"tool": name, "args": args, "result": result[:300]})
                    prompt += f"<|im_start|>user\n<tool_response>\n{result}\n</tool_response><|im_end|>\n"
                prompt += think_off
            rows.append({"question": q, "expected": answers[0], "plain": plain, "plain_ok": correct(plain, answers),
                         "tool_calls": trace, "final": final, "tools_ok": correct(final, answers)})
            r = rows[-1]
            print(f"\nQ: {q}   (expected: {answers[0]})")
            print(f"   alone      [{'OK  ' if r['plain_ok'] else 'MISS'}]: {plain[:140]}")
            for c in trace:
                print(f"   tool call  -> {c['tool']}({json.dumps(c['args'], ensure_ascii=False)[:90]})  =  {c['result'][:70]}")
            print(f"   with tools [{'OK  ' if r['tools_ok'] else 'MISS'}]: {final[:140] or '(no final answer)'}")
        minutes = (time.time() - t0) / 60

    n = len(rows)
    used = sum(bool(r["tool_calls"]) for r in rows)
    print(f"\n{n} questions in {minutes:.1f} min  |  peak RAM {ram.peak_gb:.2f} GB")
    print(f"correct alone       : {sum(r['plain_ok'] for r in rows)} / {n}")
    print(f"correct with tools  : {sum(r['tools_ok'] for r in rows)} / {n}")
    print(f"questions where it called a tool: {used} / {n}  |  total calls: {sum(len(r['tool_calls']) for r in rows)}")
    (ROOT / "logs" / "tool_eval.json").write_text(json.dumps(
        {"minutes": minutes, "peak_ram_gb": ram.peak_gb, "rows": rows}, indent=1, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    with RunLog("tool_eval"):
        main()
