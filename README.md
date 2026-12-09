# mini-llm: a GPT trained from scratch on a laptop CPU

A 162M-parameter GPT-2-style model written in plain PyTorch (no Hugging Face, no training library),
trained on one short story in about 4 minutes on an Intel i5-12500H CPU.

It learns to write fluent sentences, and then turns out to be reciting them from the book.
This repo has the code, my training logs and the experiments that showed it.

Blog post: [I Opened the Black Box: Training a GPT on My Laptop and Catching It Copying](BLOG_LINK)

## Run it

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows  (Linux/Mac: source .venv/bin/activate)
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt

python steps/05_pretraining/pretrain.py     # train (10 epochs, ~4-5 min on CPU)
python steps/06_generation/generate.py      # generate with the trained model
```

The seed is fixed (`torch.manual_seed(123)`), so you should get exactly these numbers:

```text
Parameters: 162,419,712
Ep 1 (Step 000000): Train loss 9.781, Val loss 9.933
...
Ep 7 (Step 000055): Train loss 2.104, Val loss 6.134     <- best validation loss
...
Ep 10 (Step 000085): Train loss 0.391, Val loss 6.452
Every effort moves you know," was one of the axioms he laid down across the Sevres and silver of an
exquisitely appointed luncheon-table, when, on a later day, I had again run over from Monte Carlo; and Mrs. Gis
```

I ran it three times (4.27, 4.35 and 4.36 minutes); every loss and every sentence was identical.

## What's inside

| Path | What it does |
|---|---|
| `steps/01_tokenizer` | How text becomes token IDs (BPE merges demo + GPT-2 tokenizer) |
| `steps/02_data_loader` | Input/target pairs: the target is the input shifted by one token |
| `steps/03_gpt_model` | The full GPT-2 model and its parameter count |
| `steps/04_loss` | Cross-entropy loss and perplexity of the untrained model (10.79, ~48.7k) |
| `steps/05_pretraining` | The training loop |
| `steps/06_generation` | Text generation with top-k and temperature |
| `llm/` | The model code the scripts share: data, attention, model, training |
| `data/the-verdict.txt` | The entire training set: *The Verdict* by Edith Wharton (1908, public domain) |
| `logs/` | The unedited logs from my runs (they show the file names the scripts had at the time) |

Each `steps/` folder has a `NOTES.md` with the concepts behind that step.

## My experiments

| Experiment | Command | Result | Log |
|---|---|---|---|
| Baseline, 10 epochs | `pretrain.py` | train 0.391, val 6.452; epoch-10 output copied from the book | `logs/run1_10epochs.txt` |
| A: 3 epochs | `pretrain.py --epochs 3` | val 6.348; "and I had been." | `logs/expA_3epochs.txt` |
| A: 7 epochs | `pretrain.py --epochs 7` | best val 6.134; story-like but not copied | `logs/expA_7epochs.txt` |
| B: learning rate x10 | `pretrain.py --lr 0.004` | train 5.687, val 7.451; "the the the..." | `logs/expB_lr_0.004.txt` |
| C: temperature 0.1 / 1.4 / 3.0 | `generate.py --temperature 0.1` | recites line 17 / new text / falls apart | in the blog post |

To check the memorisation yourself, search the training data for the model's epoch 8-10 sentences:

```powershell
Select-String -Path data\the-verdict.txt -Pattern "axioms he laid down", "self-confident moustache", "quite insensible to the irony"
```

They are lines 17, 55 and 119 of the book.

## Credits

- Course: [Building LLMs from scratch](https://www.youtube.com/playlist?list=PLPTV0NXA_ZSgsLAr8YCgCwhPIJNNtexWu), Vizuara
- Book: *Build a Large Language Model (From Scratch)* by Sebastian Raschka (Manning).
  The code follows its [reference implementation](https://github.com/rasbt/LLMs-from-scratch) (Apache License 2.0).
- Data: *The Verdict*, Edith Wharton (1908, public domain), as distributed with the book's repository.
