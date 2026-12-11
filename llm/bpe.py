"""
Byte-level BPE, the tokenizer algorithm behind GPT-2, GPT-4 and Qwen, written from scratch.

Training:
  1. split text into chunks with GPT-2's regex (words, numbers, punctuation, spaces stay apart)
  2. every chunk starts as its UTF-8 bytes -> 256 base tokens, so ANY text (Hindi, emoji) can be encoded
  3. repeat: find the most frequent adjacent pair of tokens, give it a new id, replace it everywhere
Encoding new text: apply the learned merges in the order they were learned.
"""
import json
from collections import Counter

import regex

# the pre-tokenization pattern GPT-2 uses
GPT2_SPLIT = r"""'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""


def _merge(ids, pair, new_id):
    out, i = [], 0
    while i < len(ids):
        if i < len(ids) - 1 and ids[i] == pair[0] and ids[i + 1] == pair[1]:
            out.append(new_id)
            i += 2
        else:
            out.append(ids[i])
            i += 1
    return tuple(out)


class BPETokenizer:
    def __init__(self):
        self.merges = {}                                # (a, b) -> new id, in learning order
        self.vocab = {i: bytes([i]) for i in range(256)}
        self.pattern = regex.compile(GPT2_SPLIT)

    def train(self, text, vocab_size, verbose_every=0):
        # count each distinct chunk once with its frequency: much faster than scanning the raw text
        words = Counter(tuple(c.encode("utf-8")) for c in self.pattern.findall(text))
        for new_id in range(256, vocab_size):
            pairs = Counter()
            for w, f in words.items():
                for p in zip(w, w[1:]):
                    pairs[p] += f
            if not pairs:
                break
            pair, count = max(pairs.items(), key=lambda kv: (kv[1], -kv[0][0], -kv[0][1]))
            self.merges[pair] = new_id
            self.vocab[new_id] = self.vocab[pair[0]] + self.vocab[pair[1]]
            words = Counter({(_merge(w, pair, new_id) if pair[0] in w else w): f for w, f in words.items()})
            if verbose_every and (new_id - 255) % verbose_every == 0:
                print(f"  merge {new_id - 255:5}: {self.vocab[pair[0]]!r:>14} + {self.vocab[pair[1]]!r:<14}"
                      f" -> {self.vocab[new_id]!r:<20} seen {count:,} times")
        return self

    def _encode_chunk(self, ids):
        ids = tuple(ids)
        while len(ids) > 1:
            # the pair that was learned EARLIEST gets merged first, like at training time
            pair = min(zip(ids, ids[1:]), key=lambda p: self.merges.get(p, float("inf")))
            if pair not in self.merges:
                break
            ids = _merge(ids, pair, self.merges[pair])
        return ids

    def encode(self, text):
        out = []
        for chunk in self.pattern.findall(text):
            out.extend(self._encode_chunk(chunk.encode("utf-8")))
        return out

    def decode(self, ids):
        return b"".join(self.vocab[i] for i in ids).decode("utf-8", errors="replace")

    def save(self, path):
        path.write_text(json.dumps({"merges": [[a, b, i] for (a, b), i in self.merges.items()]}), encoding="utf-8")

    @classmethod
    def load(cls, path):
        tok = cls()
        for a, b, i in json.loads(path.read_text(encoding="utf-8"))["merges"]:
            tok.merges[(a, b)] = i
            tok.vocab[i] = tok.vocab[a] + tok.vocab[b]
        return tok
