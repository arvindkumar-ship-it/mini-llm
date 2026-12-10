"""
Download the SMS Spam Collection (UCI), balance it and split it 70/10/20.

Writes data/sms_spam/{train,validation,test}.csv (Label: 0 = not spam, 1 = spam).

Run:  python steps/08_spam_classifier/prepare_data.py
Log:  logs/spam_prepare_data.txt
"""
import sys
from pathlib import Path

import pandas as pd
import tiktoken

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from llm.classification import create_balanced_dataset, download_spam_data, random_split
from llm.paths import DATA_DIR
from llm.runlog import RunLog

OUT = DATA_DIR / "sms_spam"


def main():
    tsv = download_spam_data(OUT)
    df = pd.read_csv(tsv, sep="\t", header=None, names=["Label", "Text"])
    print(f"\nraw dataset: {len(df):,} messages")
    print(df["Label"].value_counts().to_string())

    bal = create_balanced_dataset(df)
    print(f"\nbalanced (ham undersampled): {len(bal):,} messages")
    print(bal["Label"].value_counts().to_string())

    bal["Label"] = bal["Label"].map({"ham": 0, "spam": 1})
    train, val, test = random_split(bal, 0.7, 0.1)
    for name, part in [("train", train), ("validation", val), ("test", test)]:
        part.to_csv(OUT / f"{name}.csv", index=False)
        print(f"{name:<11}{len(part):>5} messages  ({int(part['Label'].sum())} spam)  -> data/sms_spam/{name}.csv")

    tok = tiktoken.get_encoding("gpt2")
    lengths = [len(tok.encode(t)) for t in train["Text"]]
    print(f"\ntokens per message (train): min {min(lengths)}, median {sorted(lengths)[len(lengths) // 2]}, "
          f"max {max(lengths)}  -> every message is padded to {max(lengths)} with <|endoftext|> (50256)")

    print("\nexamples:")
    for label in (1, 0):
        for t in train[train["Label"] == label]["Text"].head(2):
            print(f"  [{'spam' if label else 'ham '}] {t[:110]}")


if __name__ == "__main__":
    with RunLog("spam_prepare_data"):
        main()
