"""
Step 1 - How text becomes token IDs: Byte Pair Encoding (BPE).

Part A: BPE algorithm by hand on a tiny corpus (the practical demonstration).
Part B: GPT-2's real BPE tokenizer via tiktoken (what the rest of the series uses).

Run:  python steps/01_tokenizer/tokenizer.py
"""
from collections import Counter

import tiktoken

# ---------------- Part A: BPE algorithm demo ----------------
# Classic example: "old", "older", "finest", "lowest" with their frequencies.
# Each word ends with </w> so the model knows where a word ends.
corpus = {"old": 7, "older": 3, "finest": 9, "lowest": 4}
words = {tuple(w) + ("</w>",): f for w, f in corpus.items()}


def most_frequent_pair(words):
    pairs = Counter()
    for symbols, freq in words.items():
        for a, b in zip(symbols, symbols[1:]):
            pairs[(a, b)] += freq
    return pairs.most_common(1)[0] if pairs else None


def merge_pair(words, pair):
    merged = {}
    for symbols, freq in words.items():
        out, i = [], 0
        while i < len(symbols):
            if i < len(symbols) - 1 and (symbols[i], symbols[i + 1]) == pair:
                out.append(symbols[i] + symbols[i + 1])
                i += 2
            else:
                out.append(symbols[i])
                i += 1
        merged[tuple(out)] = freq
    return merged


print("Start (characters):", list(words))
for step in range(1, 9):
    best = most_frequent_pair(words)
    if best is None:
        break
    (pair, count) = best
    words = merge_pair(words, pair)
    print(f"Merge {step}: {pair} (freq {count}) -> {list(words)}")
# Notice: "est</w>" becomes one token -> shared by finest & lowest; "old" becomes one token.

# ---------------- Part B: GPT-2's BPE with tiktoken ----------------
tokenizer = tiktoken.get_encoding("gpt2")

text = (
    "Hello, do you like tea? <|endoftext|> In the sunlit terraces"
    " of someunknownPlace."
)
integers = tokenizer.encode(text, allowed_special={"<|endoftext|>"})
print("\nToken IDs:", integers)
print("Decoded  :", tokenizer.decode(integers))
print("Vocab size:", tokenizer.n_vocab, "| <|endoftext|> id:", tokenizer.encode("<|endoftext|>", allowed_special="all"))

# Unknown words are not a problem: they are broken into sub-word pieces
for word in ["Akwirw ier", "tokenization"]:
    ids = tokenizer.encode(word)
    print(f"{word!r} -> {ids} -> {[tokenizer.decode([i]) for i in ids]}")
