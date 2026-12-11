# Step 10 — LoRA: fine-tuning with 26x fewer trainable weights

## The idea

Fine-tuning changes a weight matrix `W` by some update `ΔW`. LoRA bets that this update doesn't need
the full size of `W`: it can be written as the product of two thin matrices, `ΔW ≈ A @ B`, with
`A` of shape (in, r) and `B` of shape (r, out), where the rank `r` is small (16 here).

So every `nn.Linear` becomes `linear(x) + alpha * (x @ A @ B)`:

- `W` (the original weights) is frozen. No gradient, no AdamW state.
- `A` starts random (Kaiming uniform), `B` starts at zero. At step 0 the update is exactly zero,
  so the model starts out identical to GPT-2.
- Only `A` and `B` train. For a 1024x1024 layer that's 2 x 1024 x 16 = 32,768 weights instead of 1,048,576.
- After training, `merge_lora` folds `alpha * A @ B` into `W`, so inference costs the same as the original model.

Code: `llm/lora.py` (`LoRALayer`, `LinearWithLoRA`, `add_lora`, `merge_lora`, `lora_state_dict`).
Peak RAM is measured by `llm/memwatch.py`, a thread that samples the process's RSS every 0.5 s.

## Run 1 — spam classifier (GPT-2 124M), same data as step 8

LoRA rank 16, alpha 16 on every Linear layer, including the new 2-class head.
AdamW lr 5e-5, weight decay 0.1, batch 8, 5 epochs, seed 123.

| | Step 8 (last block + head) | LoRA r=16 |
|---|---|---|
| Trainable parameters | 7,090,946 | **2,666,528** (2.14%) |
| Test accuracy | 95.67% | **97.00%** |
| Test loss | 0.120 | 0.098 |
| Training time | 9.9 min | 19.9 min |
| Peak RAM (process) | not measured | 2.02 GB |
| Saved file | ~523 MB (whole model) | **10.2 MB** (LoRA + head) |

The 2,666,528 matches the book's LoRA chapter exactly. LoRA was twice as slow here: the frozen
weights still run in every forward pass, the extra `x @ A @ B` runs next to every Linear layer, and
the backward pass has to go through all 12 blocks to reach the LoRA weights in the early ones.
Step 8 only back-propagated through the last block.

Log: `logs/lora_spam_r16.txt`

## Run 2 — instruction fine-tuning GPT-2 medium (355M), same data and seed as step 9

LoRA rank 16, alpha 16 on every Linear in all 24 blocks + the output layer.
lr 5e-5, batch 8, 2 epochs (232 steps).

| | Step 9 (last 12 of 24 blocks) | LoRA r=16, all 24 blocks |
|---|---|---|
| Trainable parameters | 202,619,904 | **7,898,384** (1.94% of 406,286,336) |
| Gradients + AdamW state | 2,319 MB | **90 MB** |
| Val loss after epoch 1 (step 115) | 0.710 | 0.680 |
| Val loss after epoch 2 | 0.657 | **0.654** |
| Training time | 23.89 min | 24.48 min |
| Peak RAM (process) | not measured | 4.60 GB |
| Saved file | ~1,646 MB | **30.2 MB** |

Step 9 had to freeze half the model because the full fine-tune didn't fit in RAM. With LoRA all
24 blocks adapt, and the trainable state shrinks from 2.3 GB to 90 MB.

The answer after epoch 1 was still wrong: asked to make "The chef cooks the meal every day." passive,
it repeated the sentence. After epoch 2, on the same three validation prompts (greedy):

| Instruction | Expected | LoRA |
|---|---|---|
| Active to passive: 'The chef cooks the meal every day.' | The meal is cooked by the chef every day. | The meal was cooked by the chef. |
| Noun or verb: Dance | 'Dance' can be classified as a verb. | Dance is a verb. |
| Metaphor: The book is very interesting. | The book is a page-turner. | The book is a metaphor for the human condition. |

Two right (one with the wrong tense), and the metaphor one writes the word "metaphor" instead of making one.

Logs: `logs/lora_instruct.txt`, `logs/lora_instruct_loss.png`

## Run 3 — Llama 3 grades the 110 test answers

Same 110 test instructions, same judge (Llama 3 8B in Ollama), same prompt as step 9. The LoRA
weights are merged first; merging changed the logits by at most 3.28e-4 (float32 rounding across
24 blocks). Answering took 5.3 min, grading 4.9 min.

| | Step 9 | LoRA |
|---|---|---|
| Answers scored | 109 of 110 | 110 of 110 |
| Average | 42.15 | **46.80** |
| Median | 20 | 37 |
| Scored 80 or more | 30 | 36 |
| Scored 20 or less | 58 | 54 |
| Exactly 100 | 12 | 15 |

Some answers it got wrong:

- "The car is very fast." as a simile → "The car is as fast as an elephant."
- Author of 'Pride and Prejudice' → "The author of 'Pride and Pride' is Jane Austen."
- Cloud for thunderstorms → a long sentence about "cumulus" instead of cumulonimbus.

How much to trust this:

- **It's one run with one judge.** Llama 3 gives only a few distinct numbers (37 answers got exactly 20),
  so a handful of answers moving between 20 and 80 shifts the average by several points.
  4.65 points says LoRA is at least as good as step 9 here, not that it is always better.
- **The median jump looks bigger than it is.** With 54 answers at 20 or below, the median sits right
  at the gap between the low group and the rest (34 and 40 → 37). In step 9, 58 answers were at
  20 or below, so the middle fell inside the low group (20). Four answers moving up made the difference.

Logs: `logs/lora_answer_and_score.txt`, `logs/lora_scores.json`, `logs/lora_test_responses.json`

## Summary

`python steps/10_lora/compare_lora.py` puts both tasks side by side (`logs/lora_compare.txt`, `logs/lora_compare.png`).
On both tasks LoRA matched or beat my earlier full-weight runs with 2.7x (spam) and 26x (instructions)
fewer trainable weights, and the saved files went from hundreds of MB to 10-30 MB. It was not faster on a CPU.

## Interview points

- Why does LoRA save memory? Frozen weights need no gradients and no AdamW state (two extra values
  per weight). Memory for training ≈ trainable params x 4 bytes x 3 (weight grad + 2 AdamW moments).
- Why is `B` initialised to zero? So `A @ B = 0` at the start and the model begins exactly as the pretrained one.
  If both were random, step 0 would already damage the model.
- What does rank mean here? The update is limited to `r` directions per layer. Small `r` = fewer
  weights but less freedom.
- Why isn't LoRA faster here? On a CPU the time goes into the forward and backward pass through the
  full frozen model, which LoRA doesn't skip. The savings are memory, optimizer work and file size.
- Why save only the LoRA weights? The base model is already on disk. One 1.6 GB base + many 30 MB
  adapters (one per task) instead of a full copy per task.
- Merge vs not merge? Merged: no extra compute at inference, but you can't switch adapters.
  Unmerged: switch adapters on one base model, small extra cost per layer.
