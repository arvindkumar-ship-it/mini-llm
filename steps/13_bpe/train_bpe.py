"""
Part 8: train my own byte-level BPE tokenizer (llm/bpe.py) and compare it with GPT-2's.

Training text: the 935 training examples of the step 9 instruction dataset.
Test text:     the 110 test examples (never seen in training).

Merges are learned in order, so the first k merges of one 2,000-token run ARE the tokenizer
you would get by training to 256 + k tokens: one run gives every vocabulary size.

Run:  python steps/13_bpe/train_bpe.py
Log:  logs/bpe_train.txt  (+ bpe_train.json; tokenizer saved to models/bpe_2000.json)
"""
import json
import sys
import time
from pathlib import Path

import tiktoken

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from llm.bpe import BPETokenizer
from llm.instruction import download_and_load_file, split_data
from llm.paths import DATA_DIR, MODELS_DIR
from llm.runlog import RunLog

VOCAB = 2000
SIZES = [256, 300, 500, 1000, 2000]
EXTRA = {
    "English": "The meal is cooked by the chef every day.",
    "code": "def add(a, b):\n    return a + b",
    "Hinglish": "Bhai ye model kaafi tez chal raha hai, ab next part shuru karte hain.",
    "Hindi": "मैंने अपने लैपटॉप पर एक भाषा मॉडल बनाया।",
}


def as_text(entries):
    return "\n\n".join(f"{e['instruction']}\n{e['input']}\n{e['output']}".replace("\n\n", "\n") for e in entries)


def truncated(tok, size):
    t = BPETokenizer()
    for pair, i in tok.merges.items():
        if i < size:
            t.merges[pair] = i
            t.vocab[i] = tok.vocab[i]
    return t


def show(tok, text):
    return "|".join(tok.decode([i]) for i in tok.encode(text))


def main():
    train, test, _ = split_data(download_and_load_file(str(DATA_DIR / "instruction-data.json")))
    train_text, test_text = as_text(train), as_text(test)
    print(f"training text: {len(train)} examples, {len(train_text):,} characters, "
          f"{len(train_text.encode('utf-8')):,} bytes")
    print(f"test text    : {len(test)} examples, {len(test_text):,} characters (never seen in training)\n")

    t0 = time.time()
    print(f"learning {VOCAB - 256} merges (every 250th shown):")
    tok = BPETokenizer().train(train_text, VOCAB, verbose_every=250)
    minutes = (time.time() - t0) / 60
    print(f"trained in {minutes:.2f} min")
    print("first 12 merges: " + ", ".join(repr(tok.vocab[256 + i].decode('utf-8', 'replace')) for i in range(12)))
    long = sorted(tok.vocab.values(), key=len, reverse=True)[:8]
    print("longest tokens : " + ", ".join(repr(b.decode('utf-8', 'replace')) for b in long))

    ok = sum(tok.decode(tok.encode(as_text([e]))) == as_text([e]) for e in test)
    print(f"\nlossless round trip decode(encode(x)) == x on test examples: {ok} / {len(test)}")

    gpt2 = tiktoken.get_encoding("gpt2")
    test_bytes = len(test_text.encode("utf-8"))
    print(f"\ntest text = {test_bytes:,} bytes. Fewer tokens = shorter sequences = cheaper attention.")
    print(f"{'tokenizer':28} {'vocab':>7} {'tokens':>8} {'bytes/token':>12}")
    rows = []
    for s in SIZES:
        n = len(truncated(tok, s).encode(test_text))
        rows.append({"name": f"mine, {s} tokens", "vocab": s, "tokens": n, "bytes_per_token": test_bytes / n})
    n = len(gpt2.encode(test_text, allowed_special="all"))
    rows.append({"name": "GPT-2 (OpenAI)", "vocab": gpt2.n_vocab, "tokens": n, "bytes_per_token": test_bytes / n})
    for r in rows:
        print(f"{r['name']:28} {r['vocab']:>7,} {r['tokens']:>8,} {r['bytes_per_token']:>12.2f}")

    print("\nsame sentence, token by token (| = token boundary):")
    extra = {}
    for name, text in EXTRA.items():
        mine, theirs = tok.encode(text), gpt2.encode(text)
        extra[name] = {"mine": len(mine), "gpt2": len(theirs)}
        print(f"\n{name}: {len(text.encode('utf-8'))} bytes  ->  mine {len(mine)} tokens, GPT-2 {len(theirs)} tokens")
        print(f"   mine : {show(tok, text)}")
        print(f"   GPT-2: {'|'.join(gpt2.decode([i]) for i in theirs)}")

    out = MODELS_DIR / f"bpe_{VOCAB}.json"
    tok.save(out)
    print(f"\nsaved {out.name} ({out.stat().st_size / 1024:.0f} KB, {len(tok.merges):,} merges)")
    (ROOT / "logs" / "bpe_train.json").write_text(json.dumps({
        "train_chars": len(train_text), "minutes": minutes, "roundtrip_ok": ok, "test_examples": len(test),
        "compression": rows, "examples": extra,
    }, indent=1, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    with RunLog("bpe_train"):
        main()
