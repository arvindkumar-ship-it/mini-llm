"""
Classification fine-tuning: turn a GPT into a spam / not-spam classifier.

  1. Data: SMS Spam Collection -> balance (747 spam + 747 ham) -> 70/10/20 split
  2. Pad every message to the same length with <|endoftext|> (id 50256)
  3. Replace the 50,257-way output head with Linear(emb_dim -> 2)
  4. Choose what trains: only the new head, the last transformer block (+ final LayerNorm), or everything
  5. Train on the LAST token's output: with causal attention it is the only position that has seen the whole message
"""
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import Dataset

SPAM_URLS = [
    "https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip",
    "https://f001.backblazeb2.com/file/LLMs-from-scratch/sms%2Bspam%2Bcollection.zip",   # mirror
]


def download_spam_data(folder):
    """Download and unzip the UCI SMS Spam Collection into folder/SMSSpamCollection.tsv."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    tsv = folder / "SMSSpamCollection.tsv"
    if tsv.exists():
        print(f"{tsv.name} already downloaded")
        return tsv
    zip_path = folder / "sms_spam_collection.zip"
    for url in SPAM_URLS:
        try:
            with urllib.request.urlopen(url, timeout=60) as r, open(zip_path, "wb") as f:
                f.write(r.read())
            print(f"downloaded {url}")
            break
        except Exception as e:                                  # try the mirror
            print(f"failed {url}: {e}")
    with zipfile.ZipFile(zip_path) as z:
        z.extract("SMSSpamCollection", folder)
    (folder / "SMSSpamCollection").replace(tsv)
    return tsv


def create_balanced_dataset(df):
    """Undersample 'ham' to the number of spam messages, so 'always ham' can't score well."""
    num_spam = int((df["Label"] == "spam").sum())
    ham = df[df["Label"] == "ham"].sample(num_spam, random_state=123)
    return pd.concat([ham, df[df["Label"] == "spam"]])


def random_split(df, train_frac, validation_frac):
    df = df.sample(frac=1, random_state=123).reset_index(drop=True)
    train_end = int(len(df) * train_frac)
    val_end = train_end + int(len(df) * validation_frac)
    return df[:train_end], df[train_end:val_end], df[val_end:]


class SpamDataset(Dataset):
    """pad_side="right": message, then padding (the book). The last position is a padding token.
    pad_side="left":  padding, then message. The last position is the message's own last token."""

    def __init__(self, csv_file, tokenizer, max_length=None, pad_token_id=50256, pad_side="right"):
        self.data = pd.read_csv(csv_file)
        self.encoded = [tokenizer.encode(t) for t in self.data["Text"]]
        if max_length is None:
            self.max_length = max(len(t) for t in self.encoded)
        else:
            self.max_length = max_length
            self.encoded = [t[:max_length] for t in self.encoded]
        self.encoded = [pad(t, self.max_length, pad_token_id, pad_side) for t in self.encoded]
        self.labels = self.data["Label"].tolist()

    def __getitem__(self, i):
        return torch.tensor(self.encoded[i], dtype=torch.long), torch.tensor(self.labels[i], dtype=torch.long)

    def __len__(self):
        return len(self.labels)


def pad(ids, length, pad_token_id=50256, side="right"):
    padding = [pad_token_id] * (length - len(ids))
    return ids + padding if side == "right" else padding + ids


def prepare_classifier(model, train="last_block", num_classes=2):
    """Swap the output head for a 2-class head and choose which parameters train.

    train = "head"        only the new Linear(emb_dim -> 2)
            "last_block"  head + last transformer block + final LayerNorm (the book's recipe)
            "all"         every parameter
    """
    emb_dim = model.out_head.in_features
    for p in model.parameters():
        p.requires_grad = train == "all"
    model.out_head = torch.nn.Linear(emb_dim, num_classes)        # new layer: trainable
    if train == "last_block":
        for p in list(model.trf_blocks[-1].parameters()) + list(model.final_norm.parameters()):
            p.requires_grad = True
    return model


def calc_accuracy_loader(loader, model, num_batches=None):
    model.eval()
    correct = total = 0
    n = len(loader) if num_batches is None else min(num_batches, len(loader))
    with torch.no_grad():
        for i, (x, y) in enumerate(loader):
            if i >= n:
                break
            pred = model(x)[:, -1, :].argmax(dim=-1)
            correct += (pred == y).sum().item()
            total += y.shape[0]
    return correct / total


def calc_loss_batch(x, y, model):
    return torch.nn.functional.cross_entropy(model(x)[:, -1, :], y)


def calc_loss_loader(loader, model, num_batches=None):
    n = len(loader) if num_batches is None else min(num_batches, len(loader))
    total = 0.0
    with torch.no_grad():
        for i, (x, y) in enumerate(loader):
            if i >= n:
                break
            total += calc_loss_batch(x, y, model).item()
    return total / n


def train_classifier(model, train_loader, val_loader, optimizer, num_epochs, eval_freq, eval_iter):
    hist = {"step": [], "train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}
    examples, step = 0, -1
    for epoch in range(num_epochs):
        model.train()
        for x, y in train_loader:
            optimizer.zero_grad()
            loss = calc_loss_batch(x, y, model)
            loss.backward()
            optimizer.step()
            examples += x.shape[0]
            step += 1
            if step % eval_freq == 0:
                model.eval()
                tl = calc_loss_loader(train_loader, model, eval_iter)
                vl = calc_loss_loader(val_loader, model, eval_iter)
                model.train()
                hist["step"].append(step)
                hist["train_loss"].append(tl)
                hist["val_loss"].append(vl)
                print(f"Ep {epoch + 1} (Step {step:06d}): Train loss {tl:.3f}, Val loss {vl:.3f}")
        ta = calc_accuracy_loader(train_loader, model, eval_iter)
        va = calc_accuracy_loader(val_loader, model, eval_iter)
        hist["train_acc"].append(ta)
        hist["val_acc"].append(va)
        print(f"Training accuracy: {ta * 100:.2f}% | Validation accuracy: {va * 100:.2f}%")
        model.train()
    hist["examples_seen"] = examples
    return hist


def classify_text(text, model, tokenizer, max_length, pad_token_id=50256, pad_side="right"):
    """Return ('spam' | 'not spam', P(spam))."""
    model.eval()
    ids = pad(tokenizer.encode(text)[:max_length], max_length, pad_token_id, pad_side)
    with torch.no_grad():
        probs = torch.softmax(model(torch.tensor([ids]))[:, -1, :], dim=-1)[0]
    return ("spam" if probs[1] > probs[0] else "not spam"), probs[1].item()
