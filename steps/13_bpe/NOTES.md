# Step 13 — A BPE tokenizer from scratch

Until now every model used OpenAI's GPT-2 tokenizer (tiktoken). `llm/bpe.py` is my own byte-level BPE,
the same algorithm family as GPT-2's, GPT-4's and Qwen's tokenizers.

## How it works

1. Split text into chunks with GPT-2's regex, so words, numbers, punctuation and spaces never merge across each other.
2. Every chunk starts as its UTF-8 bytes: 256 base tokens. Any text at all (Hindi, emoji, code) can be
   encoded, and there is never an "unknown" token.
3. Training: count every adjacent pair of tokens, give the most frequent pair a new id, replace it everywhere, repeat.
4. Encoding new text: apply the learned merges in the order they were learned.

Because merges are learned in order, the first k merges of one run are exactly the tokenizer you would get by
training to 256 + k tokens, so one run measured every vocabulary size below.

## My run (`logs/bpe_train.txt`)

Trained on the 935 training examples of the step 9 instruction data (99,092 bytes), 1,744 merges, in 0.08 min.
Tested on the 110 test examples (11,388 bytes) it never saw.

- **Lossless:** `decode(encode(x)) == x` for 110 / 110 test examples.
- **First merges:** `he`, ` t`, ` i`, ` a`, `en`, ` the`, `er`, ...: the most common pieces of English.
- **Longest tokens learned:** ` photosynthesis`, ` approximately`, ` chronological`, ` alphabetical`:
  words this small dataset repeats a lot.

| Tokenizer | Vocabulary | Tokens for the test text | Bytes per token |
|---|---|---|---|
| mine | 256 (bytes only) | 11,388 | 1.00 |
| mine | 300 | 7,784 | 1.46 |
| mine | 500 | 5,458 | 2.09 |
| mine | 1,000 | 4,316 | 2.64 |
| mine | 2,000 | 3,789 | 3.01 |
| GPT-2 (OpenAI) | 50,257 | 3,027 | 3.76 |

The first 44 merges alone cut the sequence by a third. After that each extra token helps less and less.
GPT-2's 25x larger vocabulary, trained on far more text, needs only 20% fewer tokens on this text (3,027 vs 3,789).

| Sentence | mine | GPT-2 |
|---|---|---|
| English: "The meal is cooked by the chef every day." | 11 tokens (`cook|ed`) | 10 tokens (`cooked`) |
| Python: `def add(a, b): return a + b` | 19 (`d|ef`, `re|t|urn`) | 15 |
| Hinglish | 35 | 25 |
| Hindi (106 bytes) | 106: one token per byte | 62 |

A tokenizer only knows what it saw. Mine never saw code or Hindi, so it falls back to bytes there; GPT-2 saw some
code and a little Hindi. This is why tokenizers for multilingual models are trained on multilingual text, and why
the same sentence costs more tokens (more compute, more money) in some languages than in others.

## Interview points

- Why bytes as the base? Nothing is ever out of vocabulary; the worst case is one token per byte.
- Why pre-split with a regex? Without it BPE would learn tokens like `dog.` and `dog!` separately, or merge across spaces.
- Trade-off of vocabulary size: bigger vocab = shorter sequences (cheaper attention, longer effective context) but a bigger
  embedding and output layer (Qwen3-0.6B spends 26% of its parameters there, step 12).
- Encoding order matters: merges are applied in the order they were learned, not greedily by length.
