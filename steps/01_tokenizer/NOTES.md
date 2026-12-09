# Step 1 — Tokenizer: Byte Pair Encoding

Video: https://www.youtube.com/watch?v=fKd8s29e-l4
Code: `tokenizer.py` · library: https://github.com/openai/tiktoken

## What the lecture covered
Why we need BPE → Word and character level tokenizers → Sub-word tokenization → BPE algorithm → BPE for LLMs → Practical demonstration → Implementing BPE in Python (tiktoken) → Key takeaways

## Key concepts
| Tokenizer | Pros | Cons |
|---|---|---|
| Word-level | meaningful tokens | huge vocab, out-of-vocabulary (OOV) problem, "boy"/"boys" unrelated |
| Character-level | tiny vocab (~256), no OOV | sequences become very long, meaning of words is lost |
| **Sub-word (BPE)** | best of both | — |

- **Sub-word rules:** frequent words stay whole; rare words are split into meaningful sub-words (e.g. "tokenization" → "token" + "ization"). Shared sub-words capture relationships (boy / boys).
- **BPE algorithm (1994, originally data compression):** start from characters → repeatedly **merge the most frequent adjacent pair** into a new token → stop at a target vocab size or after N merges.
  - Demo: `old, older, finest, lowest` → `est</w>` and `old` emerge as tokens. `</w>` marks end-of-word (so "est" at the end ≠ "est" in the middle).
- **GPT-2 BPE:** vocabulary size **50,257**; `<|endoftext|>` has the **largest ID = 50256**.
- Unknown words like "someunknownPlace" are encoded without error as several sub-word tokens → no `<|unk|>` needed.
- `tiktoken` (OpenAI, written in Rust) is ~3–6x faster than other BPE implementations — we use it instead of coding BPE training ourselves.

## Interview questions
1. **Why BPE over word/char tokenization?** Handles OOV words, keeps vocab manageable (~50k), keeps sequences short and preserves sub-word meaning.
2. **Explain the BPE algorithm.** Iteratively merge the most frequent pair of adjacent symbols until reaching the vocab size.
3. **GPT-2 vocab size?** 50,257 (50,000 merges + 256 byte tokens + `<|endoftext|>`).
4. **How does GPT handle a word never seen before?** It's split into known sub-words / bytes.
