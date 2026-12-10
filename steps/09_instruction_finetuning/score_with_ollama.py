"""
Score each test answer 0-100 with a larger local model (Llama 3 8B through Ollama), as in the book.

Needs: Ollama running (`ollama serve`, or the Ollama app) and the model pulled (`ollama pull llama3`),
and logs/instruct_test_responses.json (generate_responses.py).

Run:  python steps/09_instruction_finetuning/score_with_ollama.py            (--model llama3)
Log:  logs/instruct_scores.txt  (+ instruct_scores.json)
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from llm.instruction import check_if_running, generate_model_scores
from llm.runlog import RunLog


def main(args):
    if not check_if_running("ollama"):
        raise RuntimeError("Ollama is not running: start the Ollama app or run `ollama serve`")
    data = json.loads((ROOT / "logs" / "instruct_test_responses.json").read_text(encoding="utf-8"))
    scores = generate_model_scores(data, "model_response", model=args.model)
    print(f"\njudge: {args.model}  |  scored {len(scores)} of {len(data)} answers")
    print(f"average score: {sum(scores) / len(scores):.2f} / 100")
    buckets = [(0, 20), (20, 40), (40, 60), (60, 80), (80, 101)]
    for lo, hi in buckets:
        n = sum(lo <= s < hi for s in scores)
        print(f"  {lo:>3}-{min(hi, 100):<3}: {n:>3}  {'#' * n}")
    (ROOT / "logs" / "instruct_scores.json").write_text(
        json.dumps({"judge": args.model, "scores": scores, "average": sum(scores) / len(scores)}, indent=2),
        encoding="utf-8")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="llama3")
    a = p.parse_args()
    with RunLog("instruct_scores"):
        main(a)
