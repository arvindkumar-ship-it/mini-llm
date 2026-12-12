"""
Part 11, data: download TinyStories (GPT-4 version, Eldan & Li 2023, CDLA-Sharing-1.0) and turn it into GPT-2 token ids.
Meant for Kaggle (fast network, 2x T4); nothing here needs to run on the laptop.

Only the first --mb megabytes of the 2.2 GB training file are used (default 300 MB, about 70M tokens),
plus the whole 22 MB validation file. Saved as uint16 arrays in data/tinystories/ (git-ignored).

Run (Kaggle):  python steps/16_multi_gpu/prepare_tinystories.py
Log:           logs/tinystories_prepare.txt
"""
import argparse
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import tiktoken

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from llm.paths import DATA_DIR
from llm.runlog import RunLog

BASE = "https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/"
OUT = DATA_DIR / "tinystories"


def fetch(name, max_bytes=None):
    t = time.time()
    req = urllib.request.Request(BASE + name, headers={"Range": f"bytes=0-{max_bytes - 1}"} if max_bytes else {})
    with urllib.request.urlopen(req) as r:
        raw = r.read()
    text = raw.decode("utf-8", errors="ignore")
    if max_bytes:                                        # drop the half story at the cut
        text = text[:text.rfind("<|endoftext|>")]
    print(f"{name}: {len(raw) / 2**20:,.0f} MB in {time.time() - t:.0f} s")
    return text


def tokenize(text, enc):
    stories = [s.strip() for s in text.split("<|endoftext|>") if s.strip()]
    eot = enc.eot_token
    t = time.time()
    with ThreadPoolExecutor(8) as ex:                    # tiktoken releases the GIL, so threads help
        parts = list(ex.map(lambda s: enc.encode_ordinary(s) + [eot], stories, chunksize=2000))
    ids = np.fromiter((i for p in parts for i in p), dtype=np.uint16)
    print(f"  {len(stories):,} stories -> {len(ids):,} tokens in {time.time() - t:.0f} s")
    return ids, len(stories)


def main(args):
    OUT.mkdir(parents=True, exist_ok=True)
    enc = tiktoken.get_encoding("gpt2")
    train_text = fetch("TinyStoriesV2-GPT4-train.txt", args.mb * 2**20)
    val_text = fetch("TinyStoriesV2-GPT4-valid.txt")
    train, n_train = tokenize(train_text, enc)
    val, n_val = tokenize(val_text, enc)
    np.save(OUT / "train.npy", train)
    np.save(OUT / "val.npy", val)
    (OUT / "train.txt").write_text(train_text, encoding="utf-8")   # kept for the copying check after training
    print(f"\nsaved to {OUT}: train {len(train):,} tokens ({n_train:,} stories), val {len(val):,} tokens ({n_val:,} stories)")
    print(f"for scale: The Verdict (step 5) was 5,145 tokens; this is {len(train) / 5145:,.0f}x more")
    print(f"example story: {val_text.split('<|endoftext|>')[0].strip()[:300]}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--mb", type=int, default=300)
    a = p.parse_args()
    with RunLog("tinystories_prepare"):
        main(a)
