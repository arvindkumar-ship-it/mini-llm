"""
Part 14: an agent. Qwen3-0.6B (step 12, my code) + tools it discovers from my MCP server (mcp_server.py),
in a loop: think -> call a tool -> read the result -> call another or answer. Up to 6 steps per task.

Every task needs at least two tool calls (look something up AND compute, or count twice AND add).
Expected answers are computed in Python. The first lines of the log show the raw MCP handshake.

Run:  python steps/19_agent/agent.py
      python steps/19_agent/agent.py --task "Count the letter e in 'excellence' and multiply by 7."
Needs models/qwen3_0.6B (step 12).
Log:  logs/agent_eval.txt  (+ agent_eval.json)
"""
import argparse
import json
import sys
import time
from pathlib import Path

import torch
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from llm.mcp_client import MCPClient, as_qwen_tools
from llm.memwatch import PeakRAM, free_ram_gb
from llm.paths import MODELS_DIR
from llm.qwen3 import generate, load_qwen3
from llm.runlog import RunLog
from llm.tools import parse_tool_calls, system_prompt

DIR = MODELS_DIR / "qwen3_0.6B"
MAX_STEPS = 6
INSTRUCTION = ("You are a careful assistant. Use the tools for every calculation, every letter count, and every "
               "question about the user's own project ('my' runs, models, results): never guess those. "
               "Call one tool at a time, read its result, then continue. When you have the answer, state it in one sentence.")


def variants(x):
    if isinstance(x, int):
        return [f"{x:,}", str(x)]
    return [f"{x:.2f}", f"{x:g}", f"{x:.1f}"]


TASKS = [
    ("What is (48213 * 7129) minus (2 to the power 20)?", variants(48213 * 7129 - 2 ** 20)),
    ("Count the letter s in 'mississippi' and the letter r in 'strawberry', then add the two counts.", ["7", "seven"]),
    ("How many letters e are in the word 'reference'? Multiply that count by 12.", variants(4 * 12)),
    ("Look up in my notes the test accuracy of my LoRA spam classifier and of my step 8 spam classifier "
     "(last block + head), then compute the difference in percentage points.", variants(round(97.00 - 95.67, 2))),
    ("Find in my notes how many trainable parameters LoRA used for GPT-2 medium instruction fine-tuning, "
     "then divide 202619904 by that number.", variants(round(202619904 / 7898384, 2)) + ["25.65", "25.6"]),
    ("Find in my notes how many seconds GPT-2 355M took WITH the KV cache for 500 tokens, then compute how many "
     "tokens per second that is.", variants(round(500 / 33.2, 2)) + ["15.06", "15.1"]),
]


def correct(text, answers):
    t = text.lower().replace(",", "")
    return any(a.lower().replace(",", "") in t for a in answers)


def run_agent(task, model, tok, eos, mcp, tools):
    think_off = "<|im_start|>assistant\n<think>\n\n</think>\n\n"
    prompt = system_prompt(tools, INSTRUCTION) + f"<|im_start|>user\n{task}<|im_end|>\n{think_off}"
    steps, final = [], ""
    for _ in range(MAX_STEPS):
        ids = torch.tensor([tok.encode(prompt).ids])
        out, _ = generate(model, ids, 160, eos_ids=eos)
        reply = tok.decode(out).strip()
        calls = parse_tool_calls(reply)
        if not calls:
            final = reply
            break
        prompt += f"{reply}<|im_end|>\n"
        for name, args in calls:
            if name == "__invalid__":
                result, err = "invalid tool call JSON", True
            else:
                try:
                    result, err = mcp.call_tool(name, args)
                except RuntimeError as e:                  # e.g. unknown tool: report back, let the model retry
                    result, err = str(e), True
            steps.append({"tool": name, "args": args, "result": result[:400], "error": err})
            prompt += f"<|im_start|>user\n<tool_response>\n{result}\n</tool_response><|im_end|>\n"
        prompt += think_off
    return steps, final


def main(args):
    print(f"free RAM before start: {free_ram_gb():.1f} GB")
    wire = []
    with MCPClient([sys.executable, "-u", str(ROOT / "steps" / "19_agent" / "mcp_server.py")], log=wire) as mcp:
        tools_mcp = mcp.list_tools()
        print("MCP handshake (my client <-> my server, JSON-RPC over stdin/stdout):")
        for direction, line in wire[:5]:
            print(f"  {direction} {line[:150]}{'...' if len(line) > 150 else ''}")
        print(f"tools discovered: {', '.join(t['name'] for t in tools_mcp)}")
        tools = as_qwen_tools(tools_mcp)

        tok = Tokenizer.from_file(str(DIR / "tokenizer.json"))
        eos = {tok.token_to_id("<|im_end|>"), tok.token_to_id("<|endoftext|>")}
        rows = []
        with PeakRAM() as ram:
            model, _, _ = load_qwen3(DIR)
            tasks = [(args.task, [])] if args.task else TASKS
            t0 = time.time()
            for task, answers in tasks:
                t = time.time()
                steps, final = run_agent(task, model, tok, eos, mcp, tools)
                ok = correct(final, answers) if answers else None
                rows.append({"task": task, "expected": answers[:1], "steps": steps, "final": final, "ok": ok,
                             "seconds": time.time() - t})
                print(f"\nTASK: {task}" + (f"   (expected: {answers[0]})" if answers else ""))
                for i, s in enumerate(steps, 1):
                    print(f"  step {i}: {s['tool']}({json.dumps(s['args'], ensure_ascii=False)[:80]})"
                          f"{'  ERROR' if s['error'] else ''}  ->  {s['result'][:90]}")
                print(f"  answer [{'OK  ' if ok else ('MISS' if ok is not None else '')}]: {final[:160] or '(gave up / ran out of steps)'}"
                      f"   ({rows[-1]['seconds']:.0f} s)")
            minutes = (time.time() - t0) / 60
        print(f"\nMCP messages exchanged: {len(wire)}")

    if args.task:
        return
    n = len(rows)
    print(f"{n} tasks in {minutes:.1f} min  |  peak RAM {ram.peak_gb:.2f} GB")
    print(f"tasks solved           : {sum(r['ok'] for r in rows)} / {n}")
    print(f"tool calls             : {sum(len(r['steps']) for r in rows)} total, "
          f"{sum(s['error'] for r in rows for s in r['steps'])} returned errors")
    print(f"tasks with >= 2 calls  : {sum(len(r['steps']) >= 2 for r in rows)} / {n}")
    (ROOT / "logs" / "agent_eval.json").write_text(json.dumps(
        {"minutes": minutes, "peak_ram_gb": ram.peak_gb, "mcp_messages": len(wire), "rows": rows},
        indent=1, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--task", default=None)
    a = p.parse_args()
    with RunLog("agent_task" if a.task else "agent_eval"):
        main(a)
