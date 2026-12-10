"""
Collect every logs/spam_<base>_<train>.json and compare the runs: accuracy, training time, trainable parameters.

Run:  python steps/08_spam_classifier/compare_runs.py
Log:  logs/spam_compare_runs.txt  (+ spam_compare_runs.png)
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from llm.runlog import RunLog

ORDER = [("gpt2", "head"), ("gpt2", "head_leftpad"), ("mini", "head"), ("random", "head"),
         ("gpt2", "last_block"), ("mini", "last_block"), ("random", "last_block"), ("gpt2", "all")]


def main():
    runs = {}
    for base, train in ORDER:
        f = ROOT / "logs" / f"spam_{base}_{train}.json"
        if f.exists():
            runs[(base, train)] = json.loads(f.read_text(encoding="utf-8"))
    print(f"{'base':<8}{'trains':<12}{'trainable params':>18}{'minutes':>9}{'test before':>13}"
          f"{'train':>9}{'val':>8}{'test':>8}")
    for (base, train), r in runs.items():
        a, b = r["acc_after"], r["acc_before"]
        print(f"{base:<8}{train:<12}{r['params_trainable']:>18,}{r['minutes']:>9.2f}{b['test'] * 100:>12.2f}%"
              f"{a['train'] * 100:>8.2f}%{a['val'] * 100:>7.2f}%{a['test'] * 100:>7.2f}%")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    labels = [f"{b}\n{t.replace('_', ' ')}" for b, t in runs]
    test = [r["acc_after"]["test"] * 100 for r in runs.values()]
    mins = [r["minutes"] for r in runs.values()]
    fig, ax = plt.subplots(figsize=(10, 4.6), dpi=140)
    bars = ax.bar(labels, test, color=["#2563eb" if b == "gpt2" else "#9ca3af" for b, _ in runs], width=0.6)
    for bar, acc, m in zip(bars, test, mins):
        ax.text(bar.get_x() + bar.get_width() / 2, acc + 1, f"{acc:.1f}%\n{m:.1f} min", ha="center", fontsize=10)
    ax.axhline(50, color="#6b7280", ls="--", lw=1)
    ax.text(len(labels) - 0.5, 51.5, "coin flip (balanced data) = 50%", ha="right", fontsize=9, color="#6b7280")
    ax.set_ylim(0, 112)
    ax.set_ylabel("test accuracy (%)")
    ax.set_title("Spam classifier: same recipe, different starting weights and trainable parts", loc="left")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(ROOT / "logs" / "spam_compare_runs.png")
    print("\nchart -> logs/spam_compare_runs.png")


if __name__ == "__main__":
    with RunLog("spam_compare_runs"):
        main()
