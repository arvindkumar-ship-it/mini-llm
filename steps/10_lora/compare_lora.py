"""
Part 5 summary: LoRA vs the step 8 / step 9 recipes, read straight from the run logs (no numbers typed by hand).

Run:  python steps/10_lora/compare_lora.py
Log:  logs/lora_compare.txt  (+ lora_compare.png)
"""
import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from llm.runlog import RunLog

LOGS = ROOT / "logs"


def load(name):
    p = LOGS / name
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def row(cells, widths):
    return "  ".join(str(c).ljust(w) for c, w in zip(cells, widths))


def main():
    s8, s5 = load("spam_gpt2_last_block.json"), load("lora_spam_r16.json")
    i9, i9s = load("instruct_finetune.json"), load("instruct_scores.json")
    i5, i5s = load("lora_instruct.json"), load("lora_scores.json")

    w = [34, 16, 12, 10, 12]
    if s8 and s5:
        print("SPAM CLASSIFIER (GPT-2 124M)")
        print(row(["recipe", "trainable", "test acc", "minutes", "peak RAM"], w))
        print(row(["step 8: last block + head", f"{s8['params_trainable']:,}", f"{s8['acc_after']['test'] * 100:.2f}%",
                   f"{s8['minutes']:.1f}", "not measured"], w))
        print(row([f"part 5: LoRA r={s5['rank']} everywhere", f"{s5['params_trainable']:,}",
                   f"{s5['acc_after']['test'] * 100:.2f}%", f"{s5['minutes']:.1f}", f"{s5['peak_ram_gb']:.2f} GB"], w))
        print()

    if i9 and i5:
        print("INSTRUCTION FINE-TUNING (GPT-2 medium 355M, 2 epochs, same data and seed)")
        w2 = [34, 14, 10, 10, 12, 16]
        print(row(["recipe", "trainable", "val loss", "minutes", "peak RAM", "judge avg / med"], w2))
        j9 = f"{i9s['average']:.2f} / {statistics.median(i9s['scores']):g}" if i9s else "-"
        j5 = f"{i5s['average']:.2f} / {i5s['median']:g}" if i5s else "run lora_answer_and_score.py"
        print(row(["step 9: last 12 of 24 blocks", f"{i9['trainable_params']:,}", f"{i9['val_losses'][-1]:.3f}",
                   f"{i9['minutes']:.1f}", "not measured", j9], w2))
        print(row([f"part 5: LoRA r={i5['rank']} all 24 blocks", f"{i5['trainable_params']:,}",
                   f"{i5['val_losses'][-1]:.3f}", f"{i5['minutes']:.1f}", f"{i5['peak_ram_gb']:.2f} GB", j5], w2))

        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(8, 4), dpi=130)
        s9 = [i * 5 for i in range(len(i9["val_losses"]))]
        sl = [i * 5 for i in range(len(i5["val_losses"]))]
        ax.plot(s9, i9["val_losses"], color="#9ca3af", label=f"step 9: 12 blocks unfrozen ({i9['trainable_params'] / 1e6:.0f}M trainable)")
        ax.plot(sl, i5["val_losses"], color="#e8590c", label=f"part 5: LoRA all 24 blocks ({i5['trainable_params'] / 1e6:.1f}M trainable)")
        ax.set_xlabel("step")
        ax.set_ylabel("validation loss")
        ax.set_title("Instruction fine-tuning, GPT-2 355M: validation loss", loc="left", fontsize=10)
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(frameon=False)
        fig.tight_layout()
        fig.savefig(LOGS / "lora_compare.png")
        print("\nchart -> logs/lora_compare.png")


if __name__ == "__main__":
    with RunLog("lora_compare"):
        main()
