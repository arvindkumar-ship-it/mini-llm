# Step 16 — Pretraining my GPT on two GPUs (DDP) with real data

Step 5 trained my GPT on one short story (*The Verdict*, 5,145 tokens) and it learned to recite it: train loss 0.39,
validation loss stuck at 6.13. This step trains the same `GPTModel` class from scratch on TinyStories, on Kaggle's
free 2× Tesla T4, with the tools real pretraining uses. Nothing ran on the laptop.

## What multi-GPU training adds (`steps/16_multi_gpu/train_ddp.py`)

- **DistributedDataParallel:** one process per GPU (`torchrun --nproc_per_node=2`), each with a full copy of the model.
  After backward, the gradients are averaged across GPUs with an all-reduce over NCCL, so both copies take the same step.
- **Different data per GPU:** each process draws its own random batches (its own seed).
- **float16 autocast + GradScaler:** the T4's tensor cores run float16 matmuls; the scaler keeps small gradients from rounding to zero.
- **Gradient accumulation with `no_sync()`:** 2 micro-batches per step; the all-reduce only runs after the last one.
- **Warmup + cosine learning rate** (200 warmup steps, peak 6e-4, down to 10%) and **gradient clipping** at 1.0.

## Data (`logs/tinystories_prepare.txt`)

TinyStories (GPT-4 version, Eldan & Li 2023): the first 300 MB of the training file and the whole validation file,
tokenized with the GPT-2 tokenizer in 44 s on Kaggle.

| | Stories | Tokens |
|---|---|---|
| Training | 384,130 | 76,466,548 (14,862× The Verdict) |
| Validation | 27,630 | 5,469,024 |

The validation file's first story printed as an example begins mid-sentence ("u don't have to be scared...");
the file itself starts that way. It doesn't affect training.

## 1 GPU vs 2 GPUs (`logs/ddp_bench_1gpu.txt`, `logs/ddp_bench_2gpu.txt`)

Same model (76,802,048 parameters: 8 layers, 512 dims, 8 heads, context 256), same per-GPU batch, 50 timed steps after 10 warm-up steps.

| | Tokens per second | Per GPU | Peak GPU memory |
|---|---|---|---|
| 1× T4 | 17,281 | 17,281 | 6.26 GB |
| 2× T4 (DDP) | **30,295** | 15,147 | 6.26 GB |

**1.75× faster, 88% scaling efficiency.** The missing 12% is communication: after every step the two GPUs exchange and
average 77M gradients, and Kaggle's T4s talk over PCIe, not NVLink. While one GPU trained, the other sat at 0% (Kaggle's
monitor during the 1-GPU run: GPU 0 at 99%, GPU 1 at 0%).

## The training run (`logs/ddp_train.txt`, `logs/ddp_train_loss.png`)

3,000 steps × 16,384 tokens = 49.2M tokens in 28.4 min on 2× T4 (28,886 tokens/s including evaluation), peak GPU memory 6.26 GB.

![loss](../../logs/ddp_train_loss.png)

| Step | Tokens | Train loss | Validation loss |
|---|---|---|---|
| 250 | 4.1M | 5.216 | 3.399 |
| 1,000 | 16.4M | 2.279 | 2.187 |
| 2,000 | 32.8M | 1.862 | 1.830 |
| 3,000 | 49.2M | **1.730** | **1.725** |

(The train number at each point averages the micro-batches since the previous print, so early on it includes the first,
very high losses; that's why it starts above validation.)

**Train and validation fell together and finished 0.005 apart.** In step 5 they were 5.7 apart. Same model code, same
kind of training loop; the difference is data. With 76M tokens there is nothing small enough to memorise, so the model
has to learn how stories work.

It was still improving at the end. 49M tokens for 77M parameters is about 0.64 tokens per parameter, far below the
~20 per parameter that compute-optimal training (Chinchilla) suggests; more steps would keep lowering the loss.

## What it writes

Three stories, temperature 0.8, top-k 40:

> Once upon a time, there was a little dog named Max. Max loved to play outside. One day, he went out to play in the sun
> and it started to rain. Max was very happy and started to run around the yard. ...

> Lily wanted to bake a cake, but she knew it would be okay to make her own. ... They learned that sharing is better than
> being a king, and he could eat his vegetables instead.

Good grammar, the shape of a children's story, names that stay consistent. The logic wobbles ("it started to rain. Max
was very happy"; "sharing is better than being a king"), as expected from a 77M model after 30 minutes.

**Copying check:** 32 of 180 eight-word sequences in the three stories (18%) appear word for word somewhere in the 300 MB
of training text. TinyStories is written in a deliberately small, repetitive vocabulary, so stock phrases ("they played in
the sun all day") recur across thousands of stories; no story was reproduced. Step 5's model, by contrast, repeated whole
lines of its one book.

## Interview points

- Data parallel vs model parallel: DDP copies the whole model to each GPU and splits the data; it works while the model fits
  on one GPU. Bigger models need sharding (FSDP/ZeRO) or tensor/pipeline parallelism.
- Why all-reduce gradients, not weights: identical starting weights + identical averaged gradients = identical weights after every step.
- Scaling efficiency = speed-up ÷ number of GPUs; it drops when compute per step is small relative to gradient size or the interconnect is slow.
- `no_sync()` with gradient accumulation avoids an all-reduce per micro-batch.
- fp16 needs loss scaling (GradScaler); bf16 doesn't, but the T4 has no fast bf16.
- Overfitting is a data problem as much as a model problem: the same architecture memorised 5K tokens and generalised on 76M.
