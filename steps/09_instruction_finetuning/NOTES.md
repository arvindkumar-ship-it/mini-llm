# Step 9 — Instruction fine-tuning GPT-2 medium

## The recipe

1. **Data:** 1,100 instruction / input / response examples (the book's dataset). 325 have an
   `### Input` part, 775 are instruction only. Split 85 / 10 / 5: 935 train, 110 test, 55 validation.
2. **Prompt format (Alpaca style):** every example becomes one text:
   `Below is an instruction ... ### Instruction: ... ### Input: ... ### Response: ...`.
   Short: 40 to 91 tokens, median 56.
3. **Custom collate:** each batch is padded only to its own longest example with `<|endoftext|>` (50256).
   Targets are the inputs shifted by one. The first padding token stays (so the model learns to stop),
   the rest become `-100`, which the cross-entropy loss ignores.
4. **Model:** OpenAI GPT-2 medium (355M): 24 blocks, 1,024-dim embeddings, 16 heads.
   406,286,336 parameters in my class (354,823,168 unique, because the output layer has its own copy
   of the token embedding).
5. **What trains:** the last 12 of 24 blocks + final LayerNorm + output layer (`--train_blocks 12`):
   202,619,904 trainable parameters (50%). The book trains all of them; on my laptop (about 7.4 GB free
   RAM, CPU only) the full model plus AdamW state didn't fit, so I froze the first half.
6. AdamW, lr 5e-5, weight decay 0.1, batch 8, 2 epochs (230 steps), seed 123.

## My run

| | Train loss | Val loss |
|---|---|---|
| Before fine-tuning | 3.839 | 3.762 |
| After 1 epoch (step 115) | 0.578 | 0.710 |
| After 2 epochs (step 230) | 0.329 | 0.657 |

Training took 23.89 min on an i5-12500H. Answering the 110 test instructions took 9.2 min.

Before fine-tuning, GPT-2 medium doesn't answer: it continues the prompt. After it, the same
validation prompts (greedy decoding):

| Instruction | Expected | Fine-tuned model |
|---|---|---|
| Active to passive: 'The chef cooks the meal every day.' | The meal is cooked by the chef every day. | The meal is prepared every day by the chef. |
| Noun or verb: Dance | 'Dance' can be classified as a verb. | Dance. |
| Metaphor: The book is very interesting. | The book is a page-turner. | The book is a book. |

It learned the format and when to stop after the first epoch. Getting the content right is a separate, harder thing.

## Grading with Llama 3

Exact-match accuracy doesn't work for free text, so (like the book) a bigger model grades each answer:
Llama 3 8B, running locally in Ollama, gets the instruction, the expected answer and my model's answer
and returns a score from 0 to 100. 110 answers took 5.6 min.

```
judge: llama3  |  scored 109 of 110 answers
average score: 42.15 / 100
```

- **One answer couldn't be scored:** Llama 3 replied "Hasta luego" instead of a number, so it was skipped.
- **The judge uses few distinct numbers.** 36 answers got exactly 20, 17 got 0, 12 got 100.
  The median is 20. The average (42) sits between two groups: 30 answers scored 80 or more,
  58 scored 20 or less. So the model mostly either gets an answer right or misses it, with little in between.
- **This number is not directly comparable with the book's run.** The book fine-tunes all 24 blocks;
  I trained 12. The judge is also an LLM, so the score is a rough signal, not a measurement:
  the same answers can get a different number from a different judge or Llama 3 version.

## Interview points

- Why the prompt template? The model has to see the same structure at training and at inference
  time, and `### Response:` marks where its answer starts.
- Why `-100` in the targets? Padding isn't text to learn. PyTorch's cross-entropy skips index -100
  (`ignore_index`). One `<|endoftext|>` is kept so the model learns to end its answer.
- Why pad per batch, not to a global maximum? Fewer padding tokens → less compute per step.
- Why freeze half the model? Memory: AdamW keeps two extra values per trainable weight. Freezing 50%
  of the weights removes their gradients and optimizer state. Val loss still fell from 3.762 to 0.657.
- How do you evaluate free-form answers? Loss tells you the format is learned. For quality you need
  humans or an LLM judge, and an LLM judge has its own quirks (it can even refuse to give a number).
