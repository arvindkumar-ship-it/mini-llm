# Step 2 — Data loader: input/target pairs

Video: https://www.youtube.com/watch?v=iQZFH8dr2yI
Code: `data_loader.py` · final: `llm/data.py`

## What the lecture covered
What are input-target pairs → Coding them → Context size → Creating a DataLoader → Implementing it → Batch size & parallel computing → Stride → Effect of larger batch size → Recap

## Key concepts
- LLM training data = **input-target pairs** where the **target is the input shifted right by one token**.
- **Context size (`max_length`)** = how many tokens the model sees at once (GPT-2 uses 1024; we use small values for demos). One chunk of N tokens contains **N prediction tasks** (predict token 2 from 1, token 3 from 1–2, …).
- **Sliding window** over the whole text creates many chunks.
- **Stride** = how many tokens the window moves. `stride = 1` → heavy overlap; `stride = max_length` → no overlap, uses the whole dataset without repeating words (helps avoid overfitting).
- **PyTorch `Dataset`** defines `__len__` and `__getitem__`; **`DataLoader`** batches, shuffles and loads in parallel (`num_workers`).
- **Batch size:** larger = faster training & smoother gradient but more memory; smaller = noisier updates. `drop_last=True` drops the last incomplete batch to avoid loss spikes.
- The Verdict → **5,145 BPE tokens**.

## Interview questions
1. **How do you create training pairs for an LLM?** Slide a window of `context_length` tokens over the text; target = same window shifted by +1.
2. **What is stride and how does it affect training?** Step between windows; small stride = overlapping samples (more data but more overfitting risk), stride = context length = no overlap.
3. **Why use a DataLoader?** Efficient batching, shuffling, parallel loading.
4. **What does context length limit?** The maximum number of tokens the model can attend to in one forward pass.
