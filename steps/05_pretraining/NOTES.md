# Step 5 — Pretraining loop

Video: https://www.youtube.com/watch?v=Zxf-34voZss
Code: `pretrain.py` · final: `llm/training.py` (`train_model_simple`)

## What the lecture covered
Loss function recap → The pretraining loop → Measuring parameters (~160M) → Coding the loop → Pretraining on our dataset → Analysing results → Overfitting → Next steps

## The loop (8 steps)
1. for each **epoch**
2. for each **batch** in the train loader
3. `optimizer.zero_grad()` — clear old gradients
4. forward pass + **loss** (`calc_loss_batch`)
5. `loss.backward()` — gradients via backprop
6. `optimizer.step()` — update weights
7. every `eval_freq` steps: print train & val loss
8. after each epoch: **generate a sample** to see progress

## Settings used
- `AdamW(lr=0.0004, weight_decay=0.1)`, 10 epochs, batch 2, context 256, `eval_freq=5`, `eval_iter=5`
- ~**162M parameters** (context 256 → smaller positional matrix)

## Results to expect
- Train loss: **~9.8 → ~0.4**; val loss drops to ~6.4 then **stops improving / rises**.
- Generated text goes from "Every effort moves you,,,,,,," → grammatical sentences that copy the book.
- **Overfitting:** the dataset is tiny (5k tokens) and we run 10 epochs, so the model **memorises** the text. Fixes: much more data, fewer epochs, regularisation; decoding strategies (step 6) also reduce verbatim copying.

## Interview questions
1. **Walk through one training step.** zero_grad → forward → loss → backward → step.
2. **Why AdamW?** Adam with decoupled weight decay → better generalisation; standard for transformers.
3. **How do you detect overfitting?** Training loss keeps falling while validation loss plateaus or rises.
4. **Why call `model.train()` / `model.eval()`?** Toggle dropout (and other train-only behaviour).
